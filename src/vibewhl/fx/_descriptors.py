"""FXStageDescriptor registry, dual-mode stage descriptors, and preset spec validation."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.fx._stage_meta import _PARAM_ALIASES

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain


@dataclass(frozen=True)
class FXStageDescriptor:
    """Declarative metadata and processor factory for one registered FXChain stage."""

    name: str
    factory: Callable[[dict[str, Any]], tuple[Any, bool]]
    defaults: dict[str, Any] = field(default_factory=dict)
    param_ranges: dict[str, tuple[float | None, float | None]] = field(
        default_factory=dict
    )
    param_aliases: dict[str, str] = field(default_factory=dict)
    category: str = "utility"
    tags: tuple[str, ...] = ()
    description: str = ""
    presets: tuple[str, ...] = ()
    has_internal_mix: bool = False
    supports_sidechain_context: bool = False
    sidechain_param: str | None = None
    stream_safe: bool = False

    def build_processor(self, params: dict[str, Any]) -> tuple[Any, bool]:
        """Build ``(processor, is_plugin)`` from ``defaults`` overlaid with ``params``."""
        merged = dict(self.defaults)
        merged.update(params)
        return self.factory(merged)


FX_STAGE_REGISTRY: dict[str, FXStageDescriptor] = {}


def register_fx_stage(descriptor: FXStageDescriptor) -> FXStageDescriptor:
    """Register a declarative :class:`FXStageDescriptor` in ``FX_STAGE_REGISTRY``."""
    FX_STAGE_REGISTRY[descriptor.name] = descriptor
    return descriptor


class _DualStageDescriptor:
    """Allow calling a routing stage both on an instance and on ``FXChain``."""

    def __init__(
        self,
        method_name: str,
        public_name: str,
        class_doc: str,
        instance_doc: str,
    ) -> None:
        self._method_name = method_name
        self._public_name = public_name
        self._class_doc = class_doc
        self._instance_doc = instance_doc

    def __get__(
        self, obj: Any, owner: type[FXChain] | None = None
    ) -> Callable[..., Any]:
        if owner is None:
            from vibewhl.core._hooks import load_attr

            cls = load_attr("vibewhl.fx.chain", "FXChain")
        else:
            cls = owner
        impl = getattr(cls, self._method_name)
        sig = inspect.signature(impl)
        params = list(sig.parameters.values())
        if params and params[0].name == "self":
            sig = sig.replace(parameters=params[1:])

        @functools.wraps(impl)
        def wrapper(*args: Any, **kwargs: Any) -> FXChain:
            target = cls() if obj is None else obj
            return getattr(target, self._method_name)(*args, **kwargs)

        wrapper.__name__ = self._public_name
        wrapper.__doc__ = self._class_doc if obj is None else self._instance_doc
        wrapper.__signature__ = sig  # type: ignore[attr-defined]
        return wrapper

    def __set__(self, obj: Any, value: Any) -> None:  # pragma: no cover
        raise AttributeError(f"FXChain.{self._public_name} is read-only")


_ORIGINAL_METHODS: dict[str, Callable[..., Any]] = {}


_NON_STAGE_METHODS = {
    "add_plugin",
    "add_stage",
    "process",
    "validate",
    "process_file",
    "reset",
    "validate_streaming",
    "_is_stage_stream_safe",
    "get_stage",
    "set_stage",
    "set_enabled",
    "set_mix",
    "set_stage_param",
    "remove_stage",
    "replace_stage",
    "insert_stage",
    "move_stage",
    "clear_stages",
    "remove_modulation",
    "reorder_stage",
    "reorder",
    "bypass_stage",
    "bypass",
    "inspect",
    "set_stage_enabled",
    "set_stage_mix",
    "configure_stage",
    "modulate_param",
    "modulate",
    "add_param_modulation",
    "automate_param",
    "parallel",
    "add_parallel",
    "split_parallel",
    "stage_method_names",
    "frequency_split",
    "mid_side",
    "stages",
}


def _wrap_stage_methods(fx_chain_cls: type[Any]) -> None:
    seen: set[str] = set()
    for base in fx_chain_cls.__mro__:
        if base is object:
            continue
        for name, attr in list(base.__dict__.items()):
            if name in seen:
                continue
            seen.add(name)
            if name.startswith("_") or name in _NON_STAGE_METHODS:
                continue
            if not inspect.isfunction(attr):
                continue
            _ORIGINAL_METHODS[name] = attr
            sig = inspect.signature(attr)
            has_internal_mix = "mix" in sig.parameters

            def make_wrapper(
                method_name: str,
                original: Callable[..., Any],
                signature: inspect.Signature,
                has_mix: bool,
            ) -> Callable[..., Any]:
                @functools.wraps(original)
                def wrapped(self: FXChain, *args: Any, **kwargs: Any) -> Any:
                    enabled = bool(kwargs.pop("enabled", True))
                    stage_mix = kwargs.pop("stage_mix", None)
                    if "mix" in kwargs and not has_mix and stage_mix is None:
                        stage_mix = kwargs.pop("mix")
                    try:
                        bound = signature.bind(self, *args, **kwargs)
                        bound.apply_defaults()
                        params = dict(bound.arguments)
                        params.pop("self", None)
                    except TypeError:
                        params = {}
                    before = len(self._stages)
                    result = original(self, *args, **kwargs)
                    for slot in self._stages[before:]:
                        if slot.method_name is None:
                            slot.method_name = method_name
                            slot.name = method_name
                            slot.params = dict(params)
                        if not enabled:
                            slot.enabled = False
                        if stage_mix is not None:
                            slot.mix = float(np.clip(float(stage_mix), 0.0, 1.0))
                    return result

                return wrapped

            setattr(fx_chain_cls, name, make_wrapper(name, attr, sig, has_internal_mix))


def _build_method_processor_and_flag(
    method_name: str, params: dict[str, Any]
) -> tuple[Any, bool]:
    from vibewhl.core._hooks import load_attr

    fresh = load_attr("vibewhl.fx.chain", "FXChain")()
    if method_name == "parallel":
        fresh._add_parallel_stage(
            params.get("chains"),
            params.get("weights"),
        )
        slot = fresh._stages[0]
        return slot.processor, slot.is_plugin
    if method_name == "frequency_split":
        fresh._add_frequency_split_stage(
            params["crossovers"],
            params.get("chains"),
            weights=params.get("weights"),
            mutes=params.get("mutes"),
            solos=params.get("solos"),
            linear_phase=bool(params.get("linear_phase", False)),
            width_oct=float(params.get("width_oct", 0.22)),
        )
        slot = fresh._stages[0]
        return slot.processor, slot.is_plugin
    if method_name == "mid_side":
        fresh._add_mid_side_stage(
            params.get("mid_chain"),
            params.get("side_chain"),
            mid_gain_db=float(params.get("mid_gain_db", 0.0)),
            side_gain_db=float(params.get("side_gain_db", 0.0)),
        )
        slot = fresh._stages[0]
        return slot.processor, slot.is_plugin
    orig = _ORIGINAL_METHODS[method_name]
    orig(fresh, **params)
    if not fresh._stages:
        raise RuntimeError(f"FXChain.{method_name} did not create a stage")
    slot = fresh._stages[0]
    return slot.processor, slot.is_plugin


def _make_stage_factory(
    stage_name: str,
) -> Callable[[dict[str, Any]], tuple[Any, bool]]:
    def _factory(params: dict[str, Any]) -> tuple[Any, bool]:
        return _build_method_processor_and_flag(stage_name, params)

    return _factory


_BUILTIN_STAGE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "highpass",
        "defaults": {"cutoff_hz": 80.0},
        "param_ranges": {"cutoff_hz": (10.0, 20000.0)},
        "param_aliases": {
            "cutoff": "cutoff_hz",
            "freq": "cutoff_hz",
            "frequency": "cutoff_hz",
            "cutoff_frequency_hz": "cutoff_hz",
        },
        "category": "filter",
        "tags": ("eq", "filter"),
        "description": "High-pass filter removing sub-bass rumble below cutoff_hz.",
        "stream_safe": True,
    },
    {
        "name": "lowpass",
        "defaults": {"cutoff_hz": 16000.0},
        "param_ranges": {"cutoff_hz": (20.0, 22000.0)},
        "param_aliases": {
            "cutoff": "cutoff_hz",
            "freq": "cutoff_hz",
            "frequency": "cutoff_hz",
            "cutoff_frequency_hz": "cutoff_hz",
        },
        "category": "filter",
        "tags": ("eq", "filter"),
        "description": "Low-pass filter rolling off highs above cutoff_hz.",
        "stream_safe": True,
    },
    {
        "name": "peak_eq",
        "defaults": {"q": 1.0},
        "param_ranges": {
            "cutoff_hz": (20.0, 20000.0),
            "gain_db": (-24.0, 24.0),
            "q": (0.1, 20.0),
        },
        "param_aliases": {
            "cutoff": "cutoff_hz",
            "freq": "cutoff_hz",
            "frequency": "cutoff_hz",
            "cutoff_frequency_hz": "cutoff_hz",
            "gain": "gain_db",
        },
        "category": "eq",
        "tags": ("eq",),
        "description": "Parametric peaking EQ bell filter.",
        "stream_safe": True,
    },
    {
        "name": "low_shelf",
        "defaults": {"q": 0.707},
        "param_ranges": {
            "cutoff_hz": (20.0, 20000.0),
            "gain_db": (-24.0, 24.0),
            "q": (0.1, 10.0),
        },
        "param_aliases": {
            "cutoff": "cutoff_hz",
            "freq": "cutoff_hz",
            "frequency": "cutoff_hz",
            "cutoff_frequency_hz": "cutoff_hz",
            "gain": "gain_db",
        },
        "category": "eq",
        "tags": ("eq",),
        "description": "Low-shelving EQ filter.",
        "stream_safe": True,
    },
    {
        "name": "high_shelf",
        "defaults": {"q": 0.707},
        "param_ranges": {
            "cutoff_hz": (20.0, 20000.0),
            "gain_db": (-24.0, 24.0),
            "q": (0.1, 10.0),
        },
        "param_aliases": {
            "cutoff": "cutoff_hz",
            "freq": "cutoff_hz",
            "frequency": "cutoff_hz",
            "cutoff_frequency_hz": "cutoff_hz",
            "gain": "gain_db",
        },
        "category": "eq",
        "tags": ("eq",),
        "description": "High-shelving EQ filter.",
        "stream_safe": True,
    },
    {
        "name": "eq3",
        "defaults": {
            "low_db": 0.0,
            "mid_db": 0.0,
            "high_db": 0.0,
            "low_hz": 250.0,
            "high_hz": 3500.0,
        },
        "param_ranges": {
            "low_db": (-24.0, 24.0),
            "mid_db": (-24.0, 24.0),
            "high_db": (-24.0, 24.0),
            "low_hz": (20.0, 2000.0),
            "high_hz": (1000.0, 16000.0),
        },
        "param_aliases": {"low": "low_db", "mid": "mid_db", "high": "high_db"},
        "category": "eq",
        "tags": ("eq",),
        "description": "3-band EQ with adjustable crossover points.",
    },
    {
        "name": "compressor",
        "defaults": {
            "threshold_db": -18.0,
            "ratio": 3.5,
            "attack_ms": 8.0,
            "release_ms": 90.0,
        },
        "param_ranges": {
            "threshold_db": (-60.0, 0.0),
            "ratio": (1.0, 20.0),
            "attack_ms": (0.1, 200.0),
            "release_ms": (5.0, 2000.0),
        },
        "param_aliases": {
            "threshold": "threshold_db",
            "ratio": "ratio",
            "attack": "attack_ms",
            "release": "release_ms",
        },
        "category": "dynamics",
        "tags": ("dynamics", "compressor"),
        "description": "Dynamic range compressor.",
        "stream_safe": True,
    },
    {
        "name": "chorus",
        "defaults": {"rate_hz": 1.0, "depth": 0.2, "mix": 0.2},
        "param_ranges": {
            "rate_hz": (0.05, 10.0),
            "depth": (0.0, 1.0),
            "mix": (0.0, 1.0),
        },
        "category": "modulation",
        "tags": ("modulation",),
        "description": "Stereo modulated chorus.",
        "has_internal_mix": True,
        "stream_safe": True,
    },
    {
        "name": "delay",
        "defaults": {"delay_seconds": 0.25, "feedback": 0.25, "mix": 0.15},
        "param_ranges": {
            "delay_seconds": (0.0, 10.0),
            "feedback": (0.0, 0.99),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {
            "time": "delay_seconds",
            "delay": "delay_seconds",
            "wet": "mix",
        },
        "category": "delay",
        "tags": ("delay", "echo"),
        "description": "Stereo feedback delay.",
        "has_internal_mix": True,
        "stream_safe": True,
    },
    {
        "name": "reverb",
        "defaults": {
            "room_size": 0.5,
            "damping": 0.5,
            "wet_level": 0.25,
            "dry_level": 0.85,
            "width": 1.0,
        },
        "param_ranges": {
            "room_size": (0.0, 1.0),
            "damping": (0.0, 1.0),
            "wet_level": (0.0, 1.0),
            "dry_level": (0.0, 1.0),
            "width": (0.0, 1.0),
        },
        "param_aliases": {
            "wet": "wet_level",
            "dry": "dry_level",
            "room": "room_size",
            "size": "room_size",
            "damp": "damping",
            "width": "width",
        },
        "category": "reverb",
        "tags": ("reverb", "space"),
        "description": "Algorithmic Freeverb-style stereo reverb.",
        "stream_safe": True,
    },
    {
        "name": "distortion",
        "defaults": {"drive_db": 12.0},
        "param_ranges": {"drive_db": (0.0, 60.0)},
        "param_aliases": {"drive": "drive_db", "gain": "drive_db"},
        "category": "distortion",
        "tags": ("distortion",),
        "description": "Hyperbolic tangent overdrive distortion.",
        "stream_safe": True,
    },
    {
        "name": "gain",
        "defaults": {"gain_db": 0.0},
        "param_ranges": {"gain_db": (-60.0, 36.0)},
        "param_aliases": {"gain": "gain_db"},
        "category": "utility",
        "tags": ("level",),
        "description": "Linear output gain trim in dB.",
        "stream_safe": True,
    },
    {
        "name": "pitch_shift",
        "defaults": {
            "semitones": 0.0,
            "formant_shift": None,
            "algorithm": "pedalboard",
        },
        "param_ranges": {"semitones": (-24.0, 24.0), "formant_shift": (-24.0, 24.0)},
        "param_aliases": {"pitch": "semitones"},
        "category": "pitch",
        "tags": ("pitch", "formant"),
        "description": "Pitch shifter in semitones with optional formant preservation and algorithm selection.",
        "stream_safe": True,
    },
    {
        "name": "de_esser",
        "defaults": {
            "freq_hz": 6500.0,
            "threshold_db": -24.0,
            "ratio": 6.0,
            "attack_ms": 2.0,
            "release_ms": 40.0,
        },
        "param_ranges": {
            "freq_hz": (2000.0, 12000.0),
            "threshold_db": (-60.0, 0.0),
            "ratio": (1.0, 20.0),
            "attack_ms": (0.5, 50.0),
            "release_ms": (5.0, 250.0),
        },
        "param_aliases": {"freq": "freq_hz", "threshold": "threshold_db"},
        "category": "dynamics",
        "tags": ("dynamics", "de-esser"),
        "description": "Split-band Faust de-esser attenuating sibilance while preserving low/mid body.",
    },
    {
        "name": "convolution_reverb",
        "defaults": {
            "preset": "concert_hall",
            "wet": 0.28,
            "dry": 1.0,
            "rt60_sec": None,
            "pre_delay_ms": None,
            "hp_hz": 250.0,
            "lp_hz": 7500.0,
            "ir_path": None,
            "ir_name": None,
            "true_stereo": True,
        },
        "param_ranges": {
            "wet": (0.0, 2.0),
            "dry": (0.0, 2.0),
            "rt60_sec": (0.1, 20.0),
            "pre_delay_ms": (0.0, 250.0),
            "hp_hz": (20.0, 20000.0),
            "lp_hz": (100.0, 22000.0),
        },
        "param_aliases": {
            "rt60": "rt60_sec",
            "pre_delay": "pre_delay_ms",
            "highpass": "hp_hz",
            "lowpass": "lp_hz",
            "ir": "ir_path",
        },
        "category": "reverb",
        "tags": ("reverb", "space", "convolution"),
        "description": "True stereo convolution reverb with Abbey Road wet-return filtering.",
    },
    {
        "name": "mono_below",
        "defaults": {"cutoff_hz": 120.0},
        "param_ranges": {"cutoff_hz": (20.0, 500.0)},
        "param_aliases": {
            "cutoff": "cutoff_hz",
            "freq": "cutoff_hz",
            "frequency": "cutoff_hz",
            "cutoff_frequency_hz": "cutoff_hz",
        },
        "category": "stereo",
        "tags": ("mono", "bass"),
        "description": "Collapse low frequencies below cutoff_hz to mono for tight sub phase coherence.",
    },
    {
        "name": "stereo_width",
        "defaults": {"width": 1.2},
        "param_ranges": {"width": (0.0, 2.5)},
        "category": "stereo",
        "tags": ("width",),
        "description": "Adjust Mid/Side stereo width (0.0=mono, 1.0=original, 1.5=wide).",
        "stream_safe": True,
    },
    {
        "name": "saturate",
        "defaults": {"drive_db": 6.0, "mix": 0.35},
        "param_ranges": {"drive_db": (0.0, 36.0), "mix": (0.0, 1.0)},
        "param_aliases": {"drive": "drive_db"},
        "category": "distortion",
        "tags": ("saturation",),
        "description": "Warm analog soft-clipping saturation with dry/wet blend.",
        "has_internal_mix": True,
    },
    {
        "name": "ping_pong_delay",
        "defaults": {
            "delay_seconds": 0.375,
            "feedback": 0.32,
            "mix": 0.22,
            "hp_hz": 300.0,
            "lp_hz": 5500.0,
        },
        "param_ranges": {
            "delay_seconds": (0.01, 4.0),
            "feedback": (0.0, 0.95),
            "mix": (0.0, 1.0),
            "hp_hz": (20.0, 10000.0),
            "lp_hz": (200.0, 22000.0),
        },
        "param_aliases": {"fb": "feedback", "time": "delay_seconds"},
        "category": "delay",
        "tags": ("delay", "echo"),
        "description": "Filtered stereo ping-pong delay.",
        "has_internal_mix": True,
    },
    {
        "name": "tempo_delay",
        "defaults": {
            "note": "8n.",
            "bpm": 120.0,
            "feedback": 0.35,
            "ping_pong": True,
            "mix": 0.25,
        },
        "param_ranges": {
            "bpm": (20.0, 300.0),
            "feedback": (0.0, 0.95),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {"fb": "feedback"},
        "category": "delay",
        "tags": ("delay", "echo", "tempo-synced"),
        "description": "Tempo-synced delay using vibewhl note notation.",
        "has_internal_mix": True,
    },
    {
        "name": "phaser",
        "defaults": {"rate_hz": 0.5, "depth": 0.6, "feedback": 0.35, "mix": 0.5},
        "param_ranges": {
            "rate_hz": (0.05, 10.0),
            "depth": (0.0, 1.0),
            "feedback": (-0.95, 0.95),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {"rate": "rate_hz"},
        "category": "modulation",
        "tags": ("modulation",),
        "description": "Sweeping notch phaser.",
        "has_internal_mix": True,
        "stream_safe": True,
    },
    {
        "name": "bitcrusher",
        "defaults": {"bits": 8.0, "sample_rate_div": 1, "mix": 0.5},
        "param_ranges": {
            "bits": (1.0, 24.0),
            "sample_rate_div": (1.0, 64.0),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {"bit_depth": "bits", "sample_rate": "sample_rate_div"},
        "category": "distortion",
        "tags": ("lofi", "bitcrush"),
        "description": "Bit-depth and sample-rate crusher.",
        "has_internal_mix": True,
    },
    {
        "name": "tremolo",
        "defaults": {"rate_hz": 4.0, "depth": 0.5, "stereo_phase_deg": 0.0},
        "param_ranges": {
            "rate_hz": (0.1, 30.0),
            "depth": (0.0, 1.0),
            "stereo_phase_deg": (0.0, 360.0),
        },
        "param_aliases": {"rate": "rate_hz"},
        "category": "modulation",
        "tags": ("modulation", "tremolo"),
        "description": "Amplitude tremolo.",
    },
    {
        "name": "flanger",
        "defaults": {
            "rate_hz": 0.4,
            "depth_ms": 3.0,
            "delay_ms": 2.0,
            "feedback": 0.35,
            "mix": 0.5,
        },
        "param_ranges": {
            "rate_hz": (0.05, 10.0),
            "depth_ms": (0.1, 15.0),
            "delay_ms": (0.1, 20.0),
            "feedback": (-0.95, 0.95),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {"rate": "rate_hz"},
        "category": "modulation",
        "tags": ("modulation",),
        "description": "Stereo flanger.",
        "has_internal_mix": True,
    },
    {
        "name": "lofi",
        "defaults": {
            "wow": 0.35,
            "tone": 0.45,
            "noise": 0.15,
            "mix": 1.0,
            "seed": 24301,
        },
        "param_ranges": {
            "wow": (0.0, 1.0),
            "tone": (0.0, 1.0),
            "noise": (0.0, 1.0),
            "mix": (0.0, 1.0),
        },
        "category": "distortion",
        "tags": ("lofi",),
        "description": "Vintage tape wobble, band-limiting, and vinyl noise.",
        "has_internal_mix": True,
    },
    {
        "name": "resonant_filter",
        "defaults": {"mode": "lowpass", "cutoff_hz": 1200.0, "q": 1.5},
        "param_ranges": {"cutoff_hz": (20.0, 20000.0), "q": (0.2, 20.0)},
        "param_aliases": {
            "cutoff": "cutoff_hz",
            "freq": "cutoff_hz",
            "frequency": "cutoff_hz",
            "cutoff_frequency_hz": "cutoff_hz",
        },
        "category": "filter",
        "tags": ("filter",),
        "description": "Resonant LP/HP/BP filter.",
    },
    {
        "name": "bass_booster",
        "defaults": {"freq_hz": 100.0, "gain_db": 6.0, "ratio": 2.0},
        "param_ranges": {
            "freq_hz": (30.0, 300.0),
            "gain_db": (0.0, 18.0),
            "ratio": (1.0, 10.0),
        },
        "param_aliases": {"freq": "freq_hz", "gain": "gain_db"},
        "category": "eq",
        "tags": ("eq", "bass"),
        "description": "Low-band harmonic bass booster.",
    },
    {
        "name": "waveshaper",
        "defaults": {"drive": 0.5, "mode": "tanh", "mix": 1.0},
        "param_ranges": {"drive": (0.0, 10.0), "mix": (0.0, 1.0)},
        "category": "distortion",
        "tags": ("waveshaping",),
        "description": "Non-linear waveshaper distortion.",
        "has_internal_mix": True,
    },
    {
        "name": "slew_distortion",
        "defaults": {"max_slew": 0.15, "drive": 1.5, "mix": 1.0},
        "param_ranges": {
            "max_slew": (0.005, 1.0),
            "drive": (0.1, 10.0),
            "mix": (0.0, 1.0),
        },
        "category": "distortion",
        "tags": ("slew",),
        "description": "Slew-rate limiter distortion.",
        "has_internal_mix": True,
    },
    {
        "name": "lomm",
        "defaults": {
            "depth": 0.5,
            "low_hz": 200.0,
            "high_hz": 2500.0,
            "up_ratio": 4.0,
            "down_ratio": 4.0,
        },
        "param_ranges": {
            "depth": (0.0, 1.0),
            "low_hz": (40.0, 1000.0),
            "high_hz": (800.0, 12000.0),
            "up_ratio": (1.0, 12.0),
            "down_ratio": (1.0, 12.0),
        },
        "category": "dynamics",
        "tags": ("loudness", "multiband"),
        "description": "3-band upward/downward multiband dynamics (OTT-style).",
    },
    {
        "name": "dispersion",
        "defaults": {"freq_hz": 800.0, "stages": 8, "amount": 0.7},
        "param_ranges": {
            "freq_hz": (40.0, 12000.0),
            "stages": (1.0, 32.0),
            "amount": (0.0, 1.0),
        },
        "category": "filter",
        "tags": ("allpass",),
        "description": "Cascaded allpass phase disperser.",
    },
    {
        "name": "frequency_shifter",
        "defaults": {"shift_hz": 5.0, "mix": 0.5},
        "param_ranges": {"shift_hz": (-2000.0, 2000.0), "mix": (0.0, 1.0)},
        "category": "pitch",
        "tags": ("pitch",),
        "description": "Single-sideband Hilbert frequency shifter.",
        "has_internal_mix": True,
    },
    {
        "name": "stereo_matrix",
        "defaults": {"ll": 1.0, "lr": 0.0, "rl": 0.0, "rr": 1.0},
        "param_ranges": {
            "ll": (-2.0, 2.0),
            "lr": (-2.0, 2.0),
            "rl": (-2.0, 2.0),
            "rr": (-2.0, 2.0),
        },
        "category": "stereo",
        "tags": ("matrix",),
        "description": "2x2 stereo channel routing matrix.",
        "stream_safe": True,
    },
    {
        "name": "multitap_echo",
        "defaults": {
            "taps_ms": (120.0, 240.0, 360.0),
            "gains": (0.5, 0.35, 0.2),
            "mix": 0.3,
        },
        "param_ranges": {"mix": (0.0, 1.0)},
        "category": "delay",
        "tags": ("delay", "echo"),
        "description": "Multi-tap stereo delay.",
        "has_internal_mix": True,
    },
    {
        "name": "auto_pan",
        "defaults": {
            "bpm": None,
            "note": "2n",
            "rate_hz": None,
            "depth": 0.85,
            "phase_deg": 0.0,
        },
        "param_ranges": {
            "bpm": (20.0, 300.0),
            "rate_hz": (0.05, 20.0),
            "depth": (0.0, 1.0),
            "phase_deg": (0.0, 360.0),
        },
        "category": "modulation",
        "tags": ("pan", "automation"),
        "description": "Tempo-synced stereo pendulum auto-panner.",
    },
    {
        "name": "tape_stop",
        "defaults": {
            "start_sec": None,
            "duration_sec": None,
            "start_beat": None,
            "duration_beats": None,
            "timeline": None,
            "curve": 2.0,
            "mute_after": False,
            "silence_after_beats": 0.0,
            "silence_after_sec": 0.0,
        },
        "param_ranges": {"curve": (0.25, 8.0)},
        "category": "timing",
        "tags": ("tape", "pitch"),
        "description": "Vinyl brake / tape power-off pitch-down halt.",
    },
    {
        "name": "stutter_glitch",
        "defaults": {
            "slice_note": "16n",
            "accelerate": False,
            "bits": 6.0,
            "sample_rate_div": 4,
            "mix": 1.0,
        },
        "param_ranges": {
            "bits": (1.0, 24.0),
            "sample_rate_div": (1.0, 64.0),
            "mix": (0.0, 1.0),
        },
        "category": "timing",
        "tags": ("glitch", "stutter"),
        "description": "Glitch / bitcrush stutter fill within a beat window.",
        "has_internal_mix": True,
    },
    {
        "name": "trance_gate",
        "defaults": {
            "note": "16n",
            "duty": 0.55,
            "depth": 1.0,
            "attack_ms": 1.5,
            "release_ms": 3.5,
            "pattern": None,
        },
        "param_ranges": {
            "bpm": (20.0, 300.0),
            "duty": (0.05, 1.0),
            "depth": (0.0, 1.0),
            "attack_ms": (0.1, 50.0),
            "release_ms": (0.1, 100.0),
        },
        "category": "timing",
        "tags": ("gate", "tempo-synced"),
        "description": "Tempo-synced rhythmic gate/chopper.",
    },
    {
        "name": "automated_filter",
        "defaults": {
            "mode": "highpass",
            "high_cutoff_lane": None,
            "mix_lane": None,
            "q": 1.6,
            "order": 2,
            "hop": 512,
        },
        "param_ranges": {"q": (0.2, 20.0), "order": (1.0, 8.0), "hop": (32.0, 4096.0)},
        "category": "filter",
        "tags": ("filter", "automation"),
        "description": "Click-free time-varying LP/HP/BP filter sweep driven by AutomationLane(s).",
    },
    {
        "name": "hard_cut",
        "defaults": {
            "cut_sec": None,
            "cut_beat": None,
            "timeline": None,
            "fade_ms": 15.0,
        },
        "param_ranges": {"fade_ms": (0.0, 500.0)},
        "category": "timing",
        "tags": ("gate", "silence"),
        "description": "Abruptly mute audio (including all reverb/delay tails) to exact digital silence.",
    },
    {
        "name": "windowed",
        "defaults": {"fade_ms": 10.0},
        "param_ranges": {"fade_ms": (0.0, 500.0)},
        "category": "utility",
        "tags": ("window", "timing"),
        "description": "Apply an FXChain or callable only within [start_beat, end_beat).",
    },
    {
        "name": "dynamic_eq",
        "defaults": {
            "freq_hz": 3200.0,
            "q": 1.4,
            "threshold_db": -24.0,
            "max_cut_db": 5.0,
            "ratio": 3.0,
            "attack_ms": 8.0,
            "release_ms": 90.0,
            "trigger": None,
        },
        "param_ranges": {
            "freq_hz": (20.0, 20000.0),
            "q": (0.2, 16.0),
            "threshold_db": (-60.0, 0.0),
            "max_cut_db": (0.0, 24.0),
            "ratio": (1.0, 20.0),
            "attack_ms": (0.5, 200.0),
            "release_ms": (5.0, 2000.0),
        },
        "param_aliases": {
            "freq": "freq_hz",
            "cutoff": "freq_hz",
            "frequency": "freq_hz",
            "threshold": "threshold_db",
            "attack": "attack_ms",
            "release": "release_ms",
            "max_cut": "max_cut_db",
        },
        "category": "eq",
        "tags": ("eq", "dynamics"),
        "description": "Dynamic EQ attenuating a target band when energy exceeds threshold_db.",
        "supports_sidechain_context": True,
        "sidechain_param": "trigger",
    },
    {
        "name": "transient_shaper",
        "defaults": {"attack": 0.35, "sustain": 0.0, "ceiling_db": None},
        "param_ranges": {
            "attack": (-1.0, 1.0),
            "sustain": (-1.0, 1.0),
            "ceiling_db": (-24.0, 0.0),
        },
        "category": "dynamics",
        "tags": ("transient", "attack", "sustain"),
        "description": "Level-independent differential-envelope transient shaper.",
    },
    {
        "name": "console_strip",
        "defaults": {
            "hpf_hz": 20.0,
            "lpf_hz": 20000.0,
            "low_db": 0.0,
            "low_mid_db": 0.0,
            "high_mid_db": 0.0,
            "high_db": 0.0,
            "low_hz": 80.0,
            "low_mid_hz": 250.0,
            "high_mid_hz": 2500.0,
            "high_hz": 10000.0,
            "low_mid_q": 0.9,
            "high_mid_q": 1.1,
            "threshold_db": -18.0,
            "ratio": 2.0,
            "attack_ms": 10.0,
            "release_ms": 100.0,
            "knee_db": 6.0,
            "makeup_db": 0.0,
            "warmth": 0.0,
            "mix": 1.0,
        },
        "param_ranges": {
            "hpf_hz": (20.0, 2000.0),
            "lpf_hz": (1000.0, 20000.0),
            "low_db": (-18.0, 18.0),
            "low_mid_db": (-18.0, 18.0),
            "high_mid_db": (-18.0, 18.0),
            "high_db": (-18.0, 18.0),
            "threshold_db": (-60.0, 0.0),
            "ratio": (1.0, 20.0),
            "attack_ms": (0.1, 200.0),
            "release_ms": (10.0, 2000.0),
            "knee_db": (0.0, 24.0),
            "makeup_db": (-12.0, 24.0),
            "warmth": (-1.0, 1.0),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {
            "hpf": "hpf_hz",
            "lpf": "lpf_hz",
            "threshold": "threshold_db",
            "ratio": "ratio",
        },
        "category": "channel-strip",
        "tags": ("console", "eq", "compressor", "warmth"),
        "description": "Clean-room SSL/Harrison-style channel/bus strip.",
        "has_internal_mix": True,
    },
    {
        "name": "optical_leveler",
        "defaults": {
            "threshold_db": -18.0,
            "ratio": 3.0,
            "attack_ms": 10.0,
            "release_ms": 120.0,
            "slow_release_ms": 1500.0,
            "makeup_db": 0.0,
            "mode": "compress",
            "mix": 1.0,
            "harmonics": 0.15,
        },
        "param_ranges": {
            "threshold_db": (-60.0, 0.0),
            "ratio": (1.0, 20.0),
            "attack_ms": (1.0, 100.0),
            "release_ms": (20.0, 1000.0),
            "slow_release_ms": (200.0, 5000.0),
            "makeup_db": (-12.0, 24.0),
            "mix": (0.0, 1.0),
            "harmonics": (0.0, 1.0),
        },
        "param_aliases": {
            "threshold": "threshold_db",
            "attack": "attack_ms",
            "release": "release_ms",
        },
        "category": "dynamics",
        "tags": ("compressor", "limiter", "optical", "program-dependent"),
        "description": "Program-dependent LA-2A-style optical leveler.",
        "has_internal_mix": True,
    },
    {
        "name": "multiband_saturator",
        "defaults": {
            "crossover_hz": (120.0, 800.0, 4000.0),
            "style": "tube",
            "drive_db": 6.0,
            "mix": 1.0,
            "oversample": 4,
            "auto_gain": True,
        },
        "param_ranges": {
            "drive_db": (0.0, 36.0),
            "mix": (0.0, 1.0),
            "oversample": (1.0, 8.0),
        },
        "param_aliases": {"drive": "drive_db", "mode": "style"},
        "category": "distortion",
        "tags": ("multiband", "saturation", "crossover", "oversampling"),
        "description": "4-band Linkwitz-Riley crossover saturator with soxr oversampling.",
        "has_internal_mix": True,
    },
    {
        "name": "shimmer_reverb",
        "defaults": {
            "preset": "shimmer",
            "wet": 0.35,
            "dry": 1.0,
            "rt60_sec": 4.0,
            "shift_semitones": 12.0,
            "feedback": 0.55,
            "hp_hz": 180.0,
            "lp_hz": 8500.0,
        },
        "param_ranges": {
            "wet": (0.0, 2.0),
            "dry": (0.0, 2.0),
            "rt60_sec": (0.5, 20.0),
            "shift_semitones": (-24.0, 24.0),
            "feedback": (0.0, 0.95),
            "hp_hz": (20.0, 10000.0),
            "lp_hz": (200.0, 22000.0),
        },
        "param_aliases": {
            "wet": "wet",
            "dry": "dry",
            "rt60": "rt60_sec",
            "shift": "shift_semitones",
            "fb": "feedback",
        },
        "category": "reverb",
        "tags": ("reverb", "shimmer", "supermassive", "pitch-shifted"),
        "description": "Shimmer / supermassive lush pitch-shifted feedback reverb.",
    },
    {
        "name": "supermassive_reverb",
        "defaults": {
            "preset": "supermassive",
            "wet": 0.35,
            "dry": 1.0,
            "rt60_sec": 8.0,
            "shift_semitones": 12.0,
            "feedback": 0.55,
            "hp_hz": 180.0,
            "lp_hz": 8500.0,
        },
        "param_ranges": {
            "wet": (0.0, 2.0),
            "dry": (0.0, 2.0),
            "rt60_sec": (0.5, 30.0),
            "shift_semitones": (-24.0, 24.0),
            "feedback": (0.0, 0.95),
            "hp_hz": (20.0, 10000.0),
            "lp_hz": (200.0, 22000.0),
        },
        "param_aliases": {
            "wet": "wet",
            "dry": "dry",
            "rt60": "rt60_sec",
            "shift": "shift_semitones",
            "fb": "feedback",
        },
        "category": "reverb",
        "tags": ("reverb", "supermassive", "shimmer"),
        "description": "Supermassive wall-of-sound shimmer reverb.",
    },
    {
        "name": "future_bass_wobble",
        "defaults": {"q": 1.1, "hop": 64},
        "param_ranges": {"q": (0.2, 20.0), "hop": (16.0, 1024.0)},
        "category": "filter",
        "tags": ("filter", "wobble", "lfo", "future-bass"),
        "description": "Tempo-synced future-bass LFO lowpass wobble filter.",
    },
    {
        "name": "sidechain_duck",
        "defaults": {
            "trigger": None,
            "threshold_db": -24.0,
            "ratio": 6.0,
            "attack_ms": 5.0,
            "release_ms": 120.0,
        },
        "param_ranges": {
            "threshold_db": (-60.0, 0.0),
            "ratio": (1.0, 20.0),
            "attack_ms": (0.5, 200.0),
            "release_ms": (10.0, 1000.0),
        },
        "param_aliases": {
            "threshold": "threshold_db",
            "attack": "attack_ms",
            "release": "release_ms",
        },
        "category": "routing",
        "tags": ("routing", "sidechain", "ducking", "dynamics"),
        "description": "Duck audio using an explicit trigger or sidechain_trigger context.",
        "supports_sidechain_context": True,
        "sidechain_param": "trigger",
    },
    {
        "name": "parallel_saturate",
        "defaults": {"drive_db": 14.0, "mix": 0.25},
        "param_ranges": {"drive_db": (0.0, 60.0), "mix": (0.0, 1.0)},
        "param_aliases": {"drive": "drive_db"},
        "category": "routing",
        "tags": ("routing", "parallel", "saturation"),
        "description": "Blend unity-RMS soft-clipped parallel saturation back into the signal.",
        "has_internal_mix": True,
    },
    {
        "name": "dynamic_vocal_pocket",
        "defaults": {
            "vocal": None,
            "threshold_db": -24.0,
            "ratio": 3.0,
            "attack_ms": 10.0,
            "release_ms": 140.0,
        },
        "param_ranges": {
            "threshold_db": (-60.0, 0.0),
            "ratio": (1.0, 20.0),
            "attack_ms": (0.5, 200.0),
            "release_ms": (10.0, 1000.0),
        },
        "param_aliases": {
            "threshold": "threshold_db",
            "attack": "attack_ms",
            "release": "release_ms",
        },
        "category": "routing",
        "tags": ("routing", "sidechain", "vocal", "ducking"),
        "description": "Gently duck an instrumental bus whenever a vocal key buffer is active.",
        "supports_sidechain_context": True,
        "sidechain_param": "vocal",
    },
    {
        "name": "multiband_sidechain_duck",
        "defaults": {
            "trigger": None,
            "threshold_db": -24.0,
            "ratio": 4.0,
            "max_depth_db": 9.0,
            "attack_ms": 3.0,
            "release_ms": 95.0,
            "low_hz": None,
            "high_hz": None,
            "key_hp_hz": None,
            "key_lp_hz": None,
        },
        "param_ranges": {
            "threshold_db": (-60.0, 0.0),
            "ratio": (1.0, 20.0),
            "max_depth_db": (0.0, 36.0),
            "attack_ms": (0.5, 200.0),
            "release_ms": (10.0, 1000.0),
            "low_hz": (20.0, 20000.0),
            "high_hz": (20.0, 20000.0),
            "key_hp_hz": (20.0, 20000.0),
            "key_lp_hz": (20.0, 20000.0),
        },
        "param_aliases": {
            "threshold": "threshold_db",
            "attack": "attack_ms",
            "release": "release_ms",
        },
        "category": "routing",
        "tags": ("routing", "sidechain", "multiband", "ducking"),
        "description": "Full-band or multiband envelope-follower sidechain ducker.",
        "supports_sidechain_context": True,
        "sidechain_param": "trigger",
    },
    {
        "name": "master_bus",
        "defaults": {
            "target_lufs": -10.5,
            "ceiling_dbtp": -1.0,
            "tolerance_lufs": 0.15,
            "max_iters": 16,
            "look": None,
        },
        "param_ranges": {
            "target_lufs": (-24.0, -3.0),
            "ceiling_dbtp": (-6.0, 0.0),
            "tolerance_lufs": (0.05, 1.0),
            "max_iters": (1.0, 64.0),
        },
        "category": "mastering",
        "tags": ("mastering", "loudness", "limiter"),
        "description": "Iterative LUFS + 4x oversampled true-peak mastering bus.",
    },
    {
        "name": "ducked_dark_echo",
        "defaults": {
            "bpm": 120.0,
            "note": "4n",
            "feedback": 0.35,
            "mix": 0.25,
            "hp_hz": 280.0,
            "lp_hz": 6000.0,
            "duck_amount": 0.4,
            "wet_only": False,
        },
        "param_ranges": {
            "bpm": (20.0, 300.0),
            "feedback": (0.0, 0.95),
            "mix": (0.0, 1.0),
            "hp_hz": (20.0, 10000.0),
            "lp_hz": (200.0, 22000.0),
            "duck_amount": (0.0, 0.85),
        },
        "param_aliases": {"fb": "feedback", "duck": "duck_amount"},
        "category": "delay",
        "tags": ("delay", "echo", "ducked", "tempo-synced"),
        "description": "Tempo-synced dark filtered ping-pong echo that ducks cleanly under the dry signal.",
        "has_internal_mix": True,
    },
    {
        "name": "de_harsh_eq",
        "defaults": {"harsh_cut_db": -3.0, "mud_cut_db": -1.8, "cymbal_tame_db": -2.0},
        "param_ranges": {
            "harsh_cut_db": (-18.0, 6.0),
            "mud_cut_db": (-18.0, 6.0),
            "cymbal_tame_db": (-18.0, 6.0),
        },
        "category": "eq",
        "tags": ("eq", "anti-harshness", "de-harsh"),
        "description": "Studio anti-harshness EQ carving 300 Hz mud, 2.8 kHz fatigue, and 9.5 kHz fizz.",
    },
    {
        "name": "parallel",
        "defaults": {"chains": (), "weights": None, "enabled": True, "mix": 1.0},
        "param_ranges": {"mix": (0.0, 1.0)},
        "category": "routing",
        "tags": ("parallel", "split", "patcher"),
        "description": "Parallel multi-chain FX container with linear branch weights.",
        "has_internal_mix": True,
    },
    {
        "name": "frequency_split",
        "defaults": {
            "crossovers_hz": (200.0, 4000.0),
            "bands": (),
            "phase": "minimum",
            "taps": 1025,
            "width_oct": 0.22,
            "mix": 1.0,
            "stage_mix": None,
        },
        "param_ranges": {"mix": (0.0, 1.0), "stage_mix": (0.0, 1.0)},
        "category": "routing",
        "tags": ("multiband", "crossover", "split", "lr4", "linear-phase"),
        "description": "Multiband frequency-split FX rack with LR4 or linear-phase crossovers.",
        "has_internal_mix": True,
    },
    {
        "name": "mid_side",
        "defaults": {
            "mid": None,
            "side": None,
            "mid_gain_db": 0.0,
            "side_gain_db": 0.0,
            "mix": 1.0,
            "stage_mix": None,
        },
        "param_ranges": {
            "mid_gain_db": (-24.0, 24.0),
            "side_gain_db": (-24.0, 24.0),
            "mix": (0.0, 1.0),
            "stage_mix": (0.0, 1.0),
        },
        "category": "routing",
        "tags": ("mid-side", "stereo", "split"),
        "description": "Mid/Side stereo matrix FX rack with independent mid and side chains.",
        "has_internal_mix": True,
    },
    {
        "name": "spectral_denoise",
        "defaults": {
            "noise_profile": None,
            "reduction_db": 12.0,
            "floor_db": -24.0,
            "smoothing": 0.6,
            "n_fft": 2048,
            "hop_length": 512,
            "mix": 1.0,
        },
        "param_ranges": {
            "reduction_db": (0.0, 48.0),
            "floor_db": (-60.0, 0.0),
            "smoothing": (0.0, 0.98),
            "n_fft": (256.0, 16384.0),
            "hop_length": (32.0, 8192.0),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {
            "reduction": "reduction_db",
            "floor": "floor_db",
            "smooth": "smoothing",
        },
        "category": "restoration",
        "tags": ("restoration", "denoise", "noise-reduction", "spectral"),
        "description": "STFT Wiener-style broadband spectral denoiser with explicit or automatic noise-floor estimation.",
        "has_internal_mix": True,
    },
    {
        "name": "de_hum",
        "defaults": {
            "base_hz": 60.0,
            "harmonics": 5,
            "q": 35.0,
            "depth_db": 24.0,
            "mix": 1.0,
        },
        "param_ranges": {
            "base_hz": (20.0, 500.0),
            "harmonics": (1.0, 16.0),
            "q": (2.0, 120.0),
            "depth_db": (0.0, 60.0),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {"freq": "base_hz", "freq_hz": "base_hz", "depth": "depth_db"},
        "category": "restoration",
        "tags": ("restoration", "hum", "notch", "mains"),
        "description": "Cascaded narrow-Q IIR notch filter bank removing 50/60 Hz mains hum and harmonics.",
        "has_internal_mix": True,
    },
    {
        "name": "de_click",
        "defaults": {"sensitivity": 0.5, "max_click_ms": 2.0, "mix": 1.0},
        "param_ranges": {
            "sensitivity": (0.0, 1.0),
            "max_click_ms": (0.1, 20.0),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {"max_ms": "max_click_ms"},
        "category": "restoration",
        "tags": ("restoration", "de-click", "impulse", "vinyl"),
        "description": "Impulse click/pop detector and cubic Hermite interpolator preserving musical transients.",
        "has_internal_mix": True,
    },
    {
        "name": "de_reverb",
        "defaults": {
            "amount": 0.5,
            "decay_ms": 250.0,
            "floor_db": -18.0,
            "n_fft": 2048,
            "hop_length": 512,
            "mix": 1.0,
        },
        "param_ranges": {
            "amount": (0.0, 1.0),
            "decay_ms": (20.0, 2000.0),
            "floor_db": (-48.0, 0.0),
            "n_fft": (256.0, 16384.0),
            "hop_length": (32.0, 8192.0),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {"decay": "decay_ms", "floor": "floor_db"},
        "category": "restoration",
        "tags": ("restoration", "de-reverb", "room", "tail"),
        "description": "STFT late-reverberation suppressor attenuating room decay tails while preserving direct onsets.",
        "has_internal_mix": True,
    },
    {
        "name": "de_plosive",
        "defaults": {
            "cutoff_hz": 120.0,
            "threshold_db": -18.0,
            "max_cut_db": 12.0,
            "attack_ms": 2.0,
            "release_ms": 60.0,
            "mix": 1.0,
        },
        "param_ranges": {
            "cutoff_hz": (40.0, 400.0),
            "threshold_db": (-60.0, 0.0),
            "max_cut_db": (0.0, 30.0),
            "attack_ms": (0.2, 50.0),
            "release_ms": (5.0, 500.0),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {
            "cutoff": "cutoff_hz",
            "freq": "cutoff_hz",
            "threshold": "threshold_db",
            "max_cut": "max_cut_db",
            "attack": "attack_ms",
            "release": "release_ms",
        },
        "category": "restoration",
        "tags": ("restoration", "de-plosive", "vocal", "pop"),
        "description": "Dynamic low-band plosive tamer attenuating P/B vocal pops while preserving vocal body.",
        "has_internal_mix": True,
    },
    {
        "name": "cabinet_ir",
        "defaults": {
            "preset": "4x12_vintage",
            "ir_path": None,
            "mix": 1.0,
            "output_db": 0.0,
        },
        "param_ranges": {"mix": (0.0, 1.0), "output_db": (-24.0, 24.0)},
        "category": "amp-cab",
        "tags": ("cabinet", "ir", "guitar", "amp"),
        "presets": ("1x12_open", "2x12_combo", "4x12_vintage", "8x10_bass"),
        "description": "Minimum-phase speaker cabinet IR convolution with built-in presets or custom WAV IR.",
        "has_internal_mix": True,
    },
    {
        "name": "channel_utility",
        "defaults": {
            "dc_block": False,
            "swap_lr": False,
            "mono": False,
            "invert_left": False,
            "invert_right": False,
            "gain_db": 0.0,
        },
        "param_ranges": {"gain_db": (-60.0, 36.0)},
        "category": "utility",
        "tags": ("utility", "gain", "phase", "mono"),
        "description": "Channel utility: 10 Hz DC blocker, L/R swap, phase invert, mono sum, and trim gain.",
    },
    {
        "name": "clipper",
        "defaults": {"ceiling_db": -1.0, "drive_db": 0.0, "oversample": 2, "mix": 1.0},
        "param_ranges": {
            "ceiling_db": (-24.0, 0.0),
            "drive_db": (-12.0, 36.0),
            "oversample": (1.0, 4.0),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {"ceiling": "ceiling_db", "drive": "drive_db"},
        "category": "dynamics",
        "tags": ("clipper", "saturation", "limiter"),
        "description": "Oversampled tanh soft clipper backed by :func:`vibewhl.fx.effects.soft_clipper`.",
        "has_internal_mix": True,
    },
    {
        "name": "formant_shift",
        "defaults": {
            "semitones": 0.0,
            "n_fft": 2048,
            "hop_length": 512,
            "cepstral_order": 100,
            "mix": 1.0,
        },
        "param_ranges": {
            "semitones": (-12.0, 12.0),
            "n_fft": (256.0, 8192.0),
            "hop_length": (64.0, 4096.0),
            "cepstral_order": (8.0, 256.0),
            "mix": (0.0, 1.0),
        },
        "category": "vocal",
        "tags": ("vocal", "formant", "pitch"),
        "description": "Cepstral spectral-envelope formant shifter preserving fundamental pitch.",
        "has_internal_mix": True,
    },
    {
        "name": "guitar_amp",
        "defaults": {
            "model": "british_crunch",
            "gain": 0.5,
            "bass": 0.5,
            "mid": 0.5,
            "treble": 0.5,
            "presence": 0.5,
            "sag": 0.25,
            "output_db": 0.0,
            "mix": 1.0,
            "oversample": 4,
        },
        "param_ranges": {
            "gain": (0.0, 1.0),
            "bass": (0.0, 1.0),
            "mid": (0.0, 1.0),
            "treble": (0.0, 1.0),
            "presence": (0.0, 1.0),
            "sag": (0.0, 1.0),
            "output_db": (-24.0, 24.0),
            "mix": (0.0, 1.0),
            "oversample": (1.0, 8.0),
        },
        "category": "amp-cab",
        "tags": ("guitar", "amp", "distortion", "tube"),
        "presets": ("bass_tube", "british_crunch", "clean_twin", "modern_high_gain"),
        "description": "Standalone guitar/bass tube amp with 4x oversampled waveshaping and 3-band tone stack.",
        "has_internal_mix": True,
    },
    {
        "name": "haas_delay",
        "defaults": {"delay_ms": 12.0, "channel": "right", "mix": 1.0},
        "param_ranges": {"delay_ms": (0.1, 40.0), "mix": (0.0, 1.0)},
        "category": "stereo",
        "tags": ("stereo", "haas", "delay", "width"),
        "description": "Haas stereo widening delay (0.1..40.0 ms) with fractional-sample interpolation.",
        "has_internal_mix": True,
    },
    {
        "name": "limiter",
        "defaults": {
            "ceiling_db": -1.0,
            "release_ms": 100.0,
            "lookahead_ms": 5.0,
            "true_peak": True,
        },
        "param_ranges": {
            "ceiling_db": (-24.0, 0.0),
            "release_ms": (5.0, 2000.0),
            "lookahead_ms": (0.0, 20.0),
        },
        "param_aliases": {"ceiling": "ceiling_db", "release": "release_ms"},
        "category": "dynamics",
        "tags": ("limiter", "mastering", "dynamics"),
        "description": "Pedalboard BrickwallLimiter enforcing a peak or true-peak ceiling.",
    },
    {
        "name": "mid_side_eq",
        "defaults": {
            "mid_hp_hz": None,
            "mid_low_hz": 120.0,
            "mid_low_db": 0.0,
            "mid_peak_hz": 1000.0,
            "mid_peak_db": 0.0,
            "mid_peak_q": 1.0,
            "mid_high_hz": 8000.0,
            "mid_high_db": 0.0,
            "side_hp_hz": None,
            "side_low_hz": 120.0,
            "side_low_db": 0.0,
            "side_peak_hz": 2500.0,
            "side_peak_db": 0.0,
            "side_peak_q": 1.0,
            "side_high_hz": 8000.0,
            "side_high_db": 0.0,
        },
        "param_ranges": {
            "mid_hp_hz": (20.0, 2000.0),
            "mid_low_hz": (20.0, 2000.0),
            "mid_low_db": (-24.0, 24.0),
            "mid_peak_hz": (20.0, 20000.0),
            "mid_peak_db": (-24.0, 24.0),
            "mid_peak_q": (0.1, 20.0),
            "mid_high_hz": (1000.0, 20000.0),
            "mid_high_db": (-24.0, 24.0),
            "side_hp_hz": (20.0, 2000.0),
            "side_low_hz": (20.0, 2000.0),
            "side_low_db": (-24.0, 24.0),
            "side_peak_hz": (20.0, 20000.0),
            "side_peak_db": (-24.0, 24.0),
            "side_peak_q": (0.1, 20.0),
            "side_high_hz": (1000.0, 20000.0),
            "side_high_db": (-24.0, 24.0),
        },
        "category": "eq",
        "tags": ("eq", "mid-side", "stereo", "mastering"),
        "description": "Independent Mid/Side EQ with high-pass, low-shelf, peak, and high-shelf filters.",
    },
    {
        "name": "multiband_comp",
        "defaults": {
            "ratio_lo": 2.0,
            "ratio_mid": 2.2,
            "ratio_hi": 2.5,
            "thresh_lo": 0.22,
            "thresh_mid": 0.18,
            "thresh_hi": 0.12,
            "low_hz": 200.0,
            "high_hz": 4000.0,
        },
        "param_ranges": {
            "ratio_lo": (1.0, 20.0),
            "ratio_mid": (1.0, 20.0),
            "ratio_hi": (1.0, 20.0),
            "thresh_lo": (0.01, 1.0),
            "thresh_mid": (0.01, 1.0),
            "thresh_hi": (0.01, 1.0),
            "low_hz": (30.0, 2000.0),
            "high_hz": (500.0, 18000.0),
        },
        "category": "dynamics",
        "tags": ("compressor", "multiband", "mastering"),
        "description": "3-band LR4 mastering multiband compressor.",
    },
    {
        "name": "multiband_compressor",
        "defaults": {
            "crossover_hz": (200.0, 4000.0),
            "bands": None,
            "threshold_db": -18.0,
            "ratio": 2.0,
            "attack_ms": 10.0,
            "release_ms": 100.0,
            "makeup_db": 0.0,
            "bypass": False,
            "mix": 1.0,
        },
        "param_ranges": {
            "threshold_db": (-60.0, 0.0),
            "ratio": (1.0, 20.0),
            "attack_ms": (0.1, 200.0),
            "release_ms": (5.0, 2000.0),
            "makeup_db": (-12.0, 24.0),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {
            "threshold": "threshold_db",
            "attack": "attack_ms",
            "release": "release_ms",
        },
        "category": "dynamics",
        "tags": ("compressor", "multiband", "dynamics"),
        "description": "Parametric 2-to-4-band LR4 multiband compressor with per-band controls.",
        "has_internal_mix": True,
    },
    {
        "name": "multiband_imager",
        "defaults": {
            "crossovers": (140.0, 3500.0),
            "widths": (0.0, 1.0, 1.25),
            "linear_phase": False,
        },
        "param_ranges": {"crossovers": (20.0, 20000.0), "widths": (0.0, 2.5)},
        "category": "stereo",
        "tags": ("stereo", "imager", "multiband", "width"),
        "description": "Multiband stereo imager applying per-band width across configurable crossovers.",
    },
    {
        "name": "noise_gate",
        "defaults": {
            "threshold_db": -40.0,
            "ratio": 10.0,
            "attack_ms": 1.0,
            "release_ms": 100.0,
        },
        "param_ranges": {
            "threshold_db": (-80.0, 0.0),
            "ratio": (1.0, 100.0),
            "attack_ms": (0.1, 200.0),
            "release_ms": (5.0, 2000.0),
        },
        "param_aliases": {
            "threshold": "threshold_db",
            "attack": "attack_ms",
            "release": "release_ms",
        },
        "category": "dynamics",
        "tags": ("gate", "noise-gate", "dynamics"),
        "description": "Pedalboard NoiseGate attenuating signal segments below ``threshold_db``.",
    },
    {
        "name": "pitch_correct",
        "defaults": {
            "key": "C",
            "scale": "major",
            "retune_speed": 0.8,
            "humanize": 0.0,
            "fmin": 65.0,
            "fmax": 1000.0,
            "mix": 1.0,
        },
        "param_ranges": {
            "retune_speed": (0.0, 1.0),
            "humanize": (0.0, 1.0),
            "fmin": (30.0, 2000.0),
            "fmax": (100.0, 19200.0),
            "mix": (0.0, 1.0),
        },
        "category": "vocal",
        "tags": ("vocal", "pitch", "autotune"),
        "description": "Scale-quantized vocal pitch correction using `librosa.pyin` F0 tracking.",
        "has_internal_mix": True,
    },
    {
        "name": "rotary_speaker",
        "defaults": {
            "speed": "fast",
            "horn_rate_hz": None,
            "drum_rate_hz": None,
            "crossover_hz": 800.0,
            "doppler_depth": 0.5,
            "am_depth": 0.45,
            "stereo_width": 0.85,
            "mix": 1.0,
        },
        "param_ranges": {
            "speed": (0.05, 20.0),
            "horn_rate_hz": (0.05, 20.0),
            "drum_rate_hz": (0.05, 20.0),
            "crossover_hz": (150.0, 4000.0),
            "doppler_depth": (0.0, 1.0),
            "am_depth": (0.0, 1.0),
            "stereo_width": (0.0, 1.0),
            "mix": (0.0, 1.0),
        },
        "category": "modulation",
        "tags": ("modulation", "rotary", "leslie", "organ"),
        "description": "Split-band Leslie-style rotary speaker with horn/drum Doppler and AM stereo panning.",
        "has_internal_mix": True,
    },
    {
        "name": "soft_clipper",
        "defaults": {"ceiling_db": -0.9, "oversample": 4, "drive_db": 0.0},
        "param_ranges": {
            "ceiling_db": (-24.0, 0.0),
            "oversample": (1.0, 4.0),
            "drive_db": (-12.0, 36.0),
        },
        "param_aliases": {"ceiling": "ceiling_db", "drive": "drive_db"},
        "category": "distortion",
        "tags": ("clipper", "saturation", "mastering"),
        "description": "Oversampled tanh soft-clipper to tame transients without aliasing.",
    },
    {
        "name": "tape_delay",
        "defaults": {
            "delay_seconds": 0.35,
            "feedback": 0.45,
            "wow": 0.25,
            "flutter": 0.15,
            "saturation": 0.35,
            "lp_hz": 4800.0,
            "hp_hz": 160.0,
            "mix": 0.35,
        },
        "param_ranges": {
            "delay_seconds": (0.01, 2.5),
            "feedback": (0.0, 0.98),
            "wow": (0.0, 1.0),
            "flutter": (0.0, 1.0),
            "saturation": (0.0, 1.0),
            "lp_hz": (300.0, 21600.0),
            "hp_hz": (20.0, 4000.0),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {"fb": "feedback", "time": "delay_seconds"},
        "category": "delay",
        "tags": ("delay", "tape", "echo", "vintage"),
        "description": "Analog tape delay with wow/flutter LFOs, feedback saturation, and LP/HP damping.",
        "has_internal_mix": True,
    },
    {
        "name": "tape_warmth",
        "defaults": {"warmth": 0.0, "oversample": 4},
        "param_ranges": {"warmth": (0.0, 1.0), "oversample": (1.0, 4.0)},
        "category": "distortion",
        "tags": ("tape", "saturation", "warmth", "mastering"),
        "description": "Gentle even-harmonic warm tape saturation with HF roll-off and DC blocker.",
    },
    {
        "name": "ultrasonic_lowpass",
        "defaults": {"cutoff_hz": 18500.0, "order": 4},
        "param_ranges": {"cutoff_hz": (1000.0, 23520.0), "order": (1.0, 8.0)},
        "param_aliases": {"cutoff": "cutoff_hz", "freq": "cutoff_hz"},
        "category": "filter",
        "tags": ("filter", "lowpass", "mastering"),
        "description": "Butterworth ultrasonic lowpass filter to clean dense HF peaks before limiting.",
    },
    {
        "name": "vibrato",
        "defaults": {
            "rate_hz": 5.5,
            "depth_cents": 25.0,
            "stereo_phase_deg": 0.0,
            "mix": 1.0,
        },
        "param_ranges": {
            "rate_hz": (0.05, 25.0),
            "depth_cents": (0.0, 200.0),
            "stereo_phase_deg": (0.0, 360.0),
            "mix": (0.0, 1.0),
        },
        "param_aliases": {"rate": "rate_hz"},
        "category": "modulation",
        "tags": ("modulation", "vibrato", "pitch"),
        "description": "LFO fractional-delay pitch vibrato.",
        "has_internal_mix": True,
    },
    {
        "name": "vocoder",
        "defaults": {
            "carrier": "saw",
            "bands": 24,
            "low_hz": 80.0,
            "high_hz": 8000.0,
            "attack_ms": 5.0,
            "release_ms": 30.0,
            "formant_shift_bands": 0.0,
            "carrier_freq_hz": 110.0,
            "mix": 1.0,
        },
        "param_ranges": {
            "bands": (4.0, 64.0),
            "low_hz": (40.0, 9600.0),
            "high_hz": (80.0, 21600.0),
            "attack_ms": (0.2, 200.0),
            "release_ms": (1.0, 1000.0),
            "formant_shift_bands": (-12.0, 12.0),
            "carrier_freq_hz": (40.0, 2000.0),
            "mix": (0.0, 1.0),
        },
        "category": "vocal",
        "tags": ("vocal", "vocoder", "synth"),
        "description": "16-to-32-band Butterworth channel vocoder with external or internal carrier.",
        "has_internal_mix": True,
    },
)


_AUTO_STREAM_SAFE_STAGES: frozenset[str] = frozenset({"limiter", "noise_gate"})


def _register_builtin_stages() -> None:
    for spec in _BUILTIN_STAGE_SPECS:
        name = str(spec["name"])
        register_fx_stage(
            FXStageDescriptor(
                name=name,
                factory=_make_stage_factory(name),
                defaults=dict(spec.get("defaults", {})),
                param_ranges=dict(spec.get("param_ranges", {})),
                param_aliases=dict(spec.get("param_aliases", {})),
                category=str(spec.get("category", "utility")),
                tags=tuple(spec.get("tags", ())),
                description=str(spec.get("description", "")),
                presets=tuple(spec.get("presets", ())),
                has_internal_mix=bool(spec.get("has_internal_mix", False)),
                supports_sidechain_context=bool(
                    spec.get("supports_sidechain_context", False)
                ),
                sidechain_param=spec.get("sidechain_param"),
                stream_safe=bool(
                    spec.get("stream_safe", name in _AUTO_STREAM_SAFE_STAGES)
                ),
            )
        )
    # Auto-register any additional FXChain stage methods (e.g. amp/cab, vocal DSP,
    # tape_warmth, multiband_imager, etc.) so FX_STAGE_REGISTRY is 100% complete.
    for name in sorted(_ORIGINAL_METHODS):
        if name in FX_STAGE_REGISTRY:
            continue
        orig = _ORIGINAL_METHODS[name]
        sig = inspect.signature(orig)
        defaults: dict[str, Any] = {}
        has_mix = False
        for pname, param in sig.parameters.items():
            if pname == "self":
                continue
            if pname == "mix":
                has_mix = True
            if param.default is not inspect.Parameter.empty:
                defaults[pname] = param.default
        doc_lines = (inspect.getdoc(orig) or "").splitlines()
        desc_text = doc_lines[0].strip() if doc_lines else f"FXChain.{name} stage."
        aliases = dict(_PARAM_ALIASES.get(name, {}))
        register_fx_stage(
            FXStageDescriptor(
                name=name,
                factory=_make_stage_factory(name),
                defaults=defaults,
                param_aliases=aliases,
                category="utility",
                tags=(name,),
                description=desc_text,
                has_internal_mix=has_mix,
                stream_safe=name in _AUTO_STREAM_SAFE_STAGES,
            )
        )


def _validate_fx_stage_spec(spec: Any) -> None:
    from vibewhl.core._hooks import load_attr

    FXChain = load_attr("vibewhl.fx.chain", "FXChain")
    """Validate an FXStageSpec against FX_STAGE_REGISTRY and FXChain stage signatures."""
    from vibewhl.core.presets import FXStageSpec

    if spec.type not in FX_STAGE_REGISTRY and spec.type not in FX_STAGE_REGISTRY:
        valid = ", ".join(sorted(FX_STAGE_REGISTRY))
        raise ValueError(
            f"Unknown FXChain stage '{spec.type}'. Supported stages: {valid}"
        )
    if spec.type in ("parallel", "frequency_split"):
        raw_chains = spec.params.get("chains", [])
        if not isinstance(raw_chains, list) or not raw_chains:
            raise ValueError(
                f"Invalid parameters for FXChain stage '{spec.type}': 'chains' must be a non-empty list"
            )
        for branch in raw_chains:
            if branch is None or isinstance(branch, FXChain):
                continue
            if isinstance(branch, list):
                for item in branch:
                    if isinstance(item, dict):
                        FXStageSpec.model_validate(item)
                    elif not isinstance(item, FXStageSpec):
                        raise TypeError(
                            f"Invalid parameters for FXChain stage '{spec.type}': unsupported branch item {type(item).__name__}"
                        )
            else:
                raise TypeError(
                    f"Invalid parameters for FXChain stage '{spec.type}': unsupported branch {type(branch).__name__}"
                )
        if spec.type == "frequency_split":
            check_params = dict(spec.params)
            check_params["chains"] = [None] * len(raw_chains)
            chain = FXChain()
            method = getattr(chain, spec.type)
            try:
                method(**check_params)
            except (TypeError, ValueError, FileNotFoundError) as exc:
                raise ValueError(
                    f"Invalid parameters for FXChain stage '{spec.type}': {exc}"
                ) from exc
        return
    if spec.type == "mid_side":
        check_params = dict(spec.params)
        for key in ("mid_chain", "side_chain"):
            branch = check_params.get(key)
            if branch is None or isinstance(branch, FXChain):
                continue
            if isinstance(branch, list):
                for item in branch:
                    if isinstance(item, dict):
                        FXStageSpec.model_validate(item)
                    elif not isinstance(item, FXStageSpec):
                        raise TypeError(
                            f"Invalid parameters for FXChain stage 'mid_side': unsupported branch item {type(item).__name__}"
                        )
                check_params[key] = None
            else:
                raise TypeError(
                    f"Invalid parameters for FXChain stage 'mid_side': unsupported branch {type(branch).__name__}"
                )
        chain = FXChain()
        method = getattr(chain, spec.type)
        try:
            method(**check_params)
        except (TypeError, ValueError, FileNotFoundError) as exc:
            raise ValueError(
                f"Invalid parameters for FXChain stage '{spec.type}': {exc}"
            ) from exc
        return
    if spec.type == "convolution_reverb" and spec.params.get("ir_path") is not None:
        raise ValueError(
            "Invalid parameters for FXChain stage 'convolution_reverb': "
            "Disallowed parameter 'ir_path'; use 'preset' or 'ir_name' instead."
        )
    chain = FXChain()
    method = getattr(chain, spec.type)
    try:
        method(**spec.params)
    except (TypeError, ValueError, FileNotFoundError) as exc:
        raise ValueError(
            f"Invalid parameters for FXChain stage '{spec.type}': {exc}"
        ) from exc
