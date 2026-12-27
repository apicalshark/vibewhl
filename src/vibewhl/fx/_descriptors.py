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
    sidechain_delivery: str = "init_param"
    supports_tempo_context: bool = False
    tempo_param: str | None = None
    stream_safe: bool = False
    latency_samples: int | Callable[[dict[str, Any]], int] = 0
    deprecated: bool = False
    dispatch_mode: str = "method"
    requires_main_thread: bool = False

    def compute_latency_samples(self, params: dict[str, Any] | None = None) -> int:
        """Compute deterministic latency in samples (>= 0) for merged stage parameters."""
        merged = dict(self.defaults)
        if params:
            merged.update(params)
        spec = self.latency_samples
        val = spec(merged) if callable(spec) else spec
        return max(0, round(float(val)))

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


_FX_CHAIN_FACTORY: Callable[[], type[FXChain]] | None = None


def register_fx_chain_factory(factory: Callable[[], type[FXChain]]) -> None:
    """Register the ``FXChain`` class provider (populated by ``vibewhl.fx``)."""
    global _FX_CHAIN_FACTORY
    _FX_CHAIN_FACTORY = factory


def _get_fx_chain_cls() -> type[FXChain]:
    if _FX_CHAIN_FACTORY is None:
        raise RuntimeError(
            "FXChain factory is not registered; import vibewhl.fx first."
        )
    return _FX_CHAIN_FACTORY()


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
        cls = _get_fx_chain_cls() if owner is None else owner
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
    "add_processor",
    "add_stage",
    "clone",
    "process",
    "validate",
    "uses_dawdreamer",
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
    "registered_stage_names",
    "apply_stage",
    "frequency_split",
    "mid_side",
    "stages",
    "studio_fx",
    "freeze_payload",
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
                            desc = FX_STAGE_REGISTRY.get(method_name)
                            if desc is not None and desc.requires_main_thread:
                                if (
                                    method_name == "de_esser"
                                    and params.get("sidechain") is not None
                                ):
                                    slot.requires_main_thread = False
                                else:
                                    slot.requires_main_thread = True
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
    fresh = _get_fx_chain_cls()()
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
    if method_name not in _ORIGINAL_METHODS and method_name in FX_STAGE_REGISTRY:
        return FX_STAGE_REGISTRY[method_name].build_processor(params)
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


from vibewhl.fx._descriptor_specs_a import _BUILTIN_STAGE_SPECS_A
from vibewhl.fx._descriptor_specs_b import _BUILTIN_STAGE_SPECS_B
from vibewhl.fx._descriptor_specs_c import _BUILTIN_STAGE_SPECS_C
from vibewhl.fx._descriptor_specs_d import _BUILTIN_STAGE_SPECS_D
from vibewhl.fx._descriptor_specs_e import _BUILTIN_STAGE_SPECS_E

_BUILTIN_STAGE_SPECS: tuple[dict[str, Any], ...] = (
    _BUILTIN_STAGE_SPECS_A
    + _BUILTIN_STAGE_SPECS_B
    + _BUILTIN_STAGE_SPECS_C
    + _BUILTIN_STAGE_SPECS_D
    + _BUILTIN_STAGE_SPECS_E
)


_AUTO_STREAM_SAFE_STAGES: frozenset[str] = frozenset({"limiter", "noise_gate"})


def _binaural_pan_latency_samples(params: dict[str, Any]) -> int:
    """Compute contralateral Woodworth ITD delay in samples for ``binaural_pan``."""
    import math

    mix = float(params.get("mix", 1.0))
    if mix <= 0.0:
        return 0
    az = float(params.get("azimuth_deg", 0.0))
    el = float(params.get("elevation_deg", 0.0))
    hr = float(params.get("head_radius_m", 0.0875))
    from vibewhl.fx.spatial import _woodworth_itd_samples

    itd = float(_woodworth_itd_samples(math.radians(az), math.radians(el), hr))
    return max(0, round(abs(itd)))


_BUILTIN_STAGE_LATENCY: dict[str, int | Callable[[dict[str, Any]], int]] = {
    "binaural_pan": _binaural_pan_latency_samples,
    "stompbox_drive": lambda p: 3 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "guitar_amp": lambda p: 2 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "lofi": lambda p: 205 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "resonant_filter": lambda p: 8 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "rotary_speaker": lambda p: 91 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "step_filter": lambda p: 22 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "vibrato": lambda p: 118 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "vinyl_emulator": lambda p: 20 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "vocoder": lambda p: 265 if float(p.get("mix", 1.0)) > 0.0 else 0,
}

_TEMPO_CONTEXT_BUILTIN_STAGES: frozenset[str] = frozenset(
    {
        "tempo_delay",
        "auto_pan",
        "ducked_dark_echo",
        "binaural_orbit",
        "step_filter",
    }
)


_REQUIRES_MAIN_THREAD_STAGES: frozenset[str] = frozenset(
    {
        "studio_reverb",
        "spring_reverb",
        "gated_reverb",
        "shimmer_reverb",
        "supermassive_reverb",
        "de_esser",
    }
)


def _make_function_stage_factory(
    stage_name: str,
) -> Callable[[dict[str, Any]], tuple[Any, bool]]:
    """Build a lazy callable processor wrapping a function-mode spatial or Control Room DSP."""

    def _factory(params: dict[str, Any]) -> tuple[Any, bool]:
        from vibewhl.fx import ambisonics as _amb
        from vibewhl.fx import control_room as _cr

        fn_map: dict[str, Callable[..., Any]] = {
            "encode_foa_ambix": _amb.encode_foa_ambix,
            "fuma_to_ambix": _amb.fuma_to_ambix,
            "rotate_foa_ambix": _amb.rotate_foa_ambix,
            "convolve_foa_bformat": _amb.convolve_foa_bformat,
            "decode_foa_binaural": _amb.decode_foa_binaural,
            "decode_foa_surround": _amb.decode_foa_surround,
            "downmix_surround_to_stereo": _amb.downmix_surround_to_stereo,
            "apply_speaker_profile": _cr.apply_speaker_profile,
            "apply_headphone_cal": _cr.apply_headphone_cal,
            "apply_binaural_crossfeed": _cr.apply_binaural_crossfeed,
            "apply_channel_mode": _cr.apply_channel_mode,
            "apply_control_room_dsp": _cr.apply_control_room_dsp,
        }
        fn = fn_map[stage_name]
        bound = dict(params)

        def _proc(buf: Any) -> Any:
            return fn(buf, **bound)

        return _proc, False

    return _factory


def _register_builtin_stages() -> None:
    for spec in _BUILTIN_STAGE_SPECS:
        name = str(spec["name"])
        dispatch_mode = str(spec.get("dispatch_mode", "method"))
        factory = (
            _make_function_stage_factory(name)
            if dispatch_mode == "function"
            else _make_stage_factory(name)
        )
        register_fx_stage(
            FXStageDescriptor(
                name=name,
                factory=factory,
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
                sidechain_delivery=str(spec.get("sidechain_delivery", "init_param")),
                supports_tempo_context=bool(
                    spec.get(
                        "supports_tempo_context",
                        name in _TEMPO_CONTEXT_BUILTIN_STAGES,
                    )
                ),
                tempo_param=spec.get(
                    "tempo_param",
                    "bpm" if name in _TEMPO_CONTEXT_BUILTIN_STAGES else None,
                ),
                stream_safe=bool(
                    spec.get("stream_safe", name in _AUTO_STREAM_SAFE_STAGES)
                ),
                latency_samples=spec.get(
                    "latency_samples", _BUILTIN_STAGE_LATENCY.get(name, 0)
                ),
                deprecated=bool(spec.get("deprecated", False)),
                dispatch_mode=dispatch_mode,
                requires_main_thread=bool(
                    spec.get(
                        "requires_main_thread",
                        name in _REQUIRES_MAIN_THREAD_STAGES,
                    )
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
    from vibewhl.fx._studio_registry import register_studio_fx_stages

    register_studio_fx_stages(register_fx_stage, FXStageDescriptor)


DISALLOWED_PRESET_STAGE_PARAMS: dict[str, dict[str, str]] = {
    "convolution_reverb": {
        "ir_path": "use 'preset' or 'ir_name' instead.",
    },
    "cabinet_ir": {
        "ir_path": (
            "use 'preset' ('1x12_open', '2x12_combo', '4x12_vintage', '8x10_bass') instead."
        ),
    },
    "NamFX": {
        "weights_json": (
            "use 'model' ('clean_twin', 'crunch_plex', 'high_gain_5150', or 'warm_bass') instead."
        ),
    },
}


def _check_disallowed_preset_stage_params(
    stage_type: str,
    params: dict[str, Any],
    *,
    preset_name: str | None = None,
) -> None:
    disallowed = DISALLOWED_PRESET_STAGE_PARAMS.get(stage_type)
    if not disallowed:
        return
    for param_name, guidance in disallowed.items():
        if params.get(param_name) is not None:
            if preset_name is not None:
                raise ValueError(
                    f"Disallowed parameter '{param_name}' for FXChain stage '{stage_type}' "
                    f"in preset '{preset_name}'; {guidance}"
                )
            raise ValueError(
                f"Invalid parameters for FXChain stage '{stage_type}': "
                f"Disallowed parameter '{param_name}'; {guidance}"
            )


def _validate_fx_stage_spec(spec: Any) -> None:
    """Validate an FXStageSpec against FX_STAGE_REGISTRY and FXChain stage signatures."""
    FXChain = _get_fx_chain_cls()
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
    if (
        spec.type == "effect_rack"
        and isinstance(spec.params, dict)
        and ("rack" in spec.params or "rack_preset" in spec.params)
    ):
        from vibewhl.core.presets import Preset

        raw_rack = spec.params.get("rack", spec.params.get("rack_preset"))
        if getattr(raw_rack, "_is_audio_effect_rack", False):
            return
        rack_preset = (
            raw_rack
            if isinstance(raw_rack, Preset)
            else Preset.model_validate(raw_rack)
        )
        if rack_preset.kind != "audio_effect_rack":
            raise ValueError(
                f"Invalid parameters for FXChain stage 'effect_rack': "
                f"embedded rack preset must have kind='audio_effect_rack', got '{rack_preset.kind}'."
            )
        # Recursively validate nested chain/post_fx presets (including nested racks)
        rack_params = rack_preset.params or {}
        for ch_entry in rack_params.get("chains", []) or []:
            if isinstance(ch_entry, dict) and ch_entry.get("fx") is not None:
                Preset.model_validate(ch_entry["fx"])
        if rack_params.get("post_fx") is not None:
            Preset.model_validate(rack_params["post_fx"])
        return
    _check_disallowed_preset_stage_params(spec.type, spec.params)
    chain = FXChain()
    desc = FX_STAGE_REGISTRY.get(spec.type)
    try:
        if desc is not None and desc.dispatch_mode == "studio_fx":
            chain.studio_fx(spec.type, **spec.params)
        else:
            getattr(chain, spec.type)(**spec.params)
    except (TypeError, ValueError, FileNotFoundError) as exc:
        raise ValueError(
            f"Invalid parameters for FXChain stage '{spec.type}': {exc}"
        ) from exc
