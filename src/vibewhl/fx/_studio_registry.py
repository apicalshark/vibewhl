"""Lazy FX_STAGE_REGISTRY descriptors and typed dispatch helpers for PR #203 studio FX."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from vibewhl.core.errors import LookupValidationError, ParameterValidationError
from vibewhl.fx._studio_meta_a import (
    _STUDIO_FX_DEFAULTS_A,
    _STUDIO_FX_RANGES_A,
)
from vibewhl.fx._studio_meta_b import _STUDIO_FX_DEFAULTS_B
from vibewhl.fx._studio_meta_c import _STUDIO_FX_RANGES_B
from vibewhl.fx._studio_specs_a import _STUDIO_FX_SPECS_A
from vibewhl.fx._studio_specs_b import _STUDIO_FX_SPECS_B

# (module_path, category, description, presets, has_internal_mix)
_STUDIO_FX_SPECS: dict[str, tuple[str, str, str, tuple[str, ...], bool]] = {
    **_STUDIO_FX_SPECS_A,
    **_STUDIO_FX_SPECS_B,
}
_STUDIO_FX_DEFAULTS: dict[str, dict[str, Any]] = {
    **_STUDIO_FX_DEFAULTS_A,
    **_STUDIO_FX_DEFAULTS_B,
}
_STUDIO_FX_RANGES: dict[str, dict[str, tuple[float | None, float | None]]] = {
    **_STUDIO_FX_RANGES_A,
    **_STUDIO_FX_RANGES_B,
}

_STUDIO_FX_BY_QUALNAME: dict[tuple[str, str], str] = {
    (spec[0], stage_name): stage_name for stage_name, spec in _STUDIO_FX_SPECS.items()
}

_NON_PROCESSOR_ANALYZERS: dict[tuple[str, str], str] = {
    ("vibewhl.fx.aquanode_spectral", "EcoSee"): (
        "EcoSee is a bioacoustic analyzer returning EcoSeeResult via .analyze(), "
        "not an audio-processing FXStage, and cannot be added to an FXChain."
    ),
}
_NON_PROCESSOR_ANALYZER_NAMES: dict[str, str] = {
    cls_name: msg for (_, cls_name), msg in _NON_PROCESSOR_ANALYZERS.items()
}

_STUDIO_FX_CLASS_CACHE: dict[str, type[Any]] = {}

# Verified mathematically memoryless (odd-chunk invariant) studio FX.
_STREAM_SAFE_STUDIO_FX: frozenset[str] = frozenset(
    {
        "EMixFX",
        "PMixFX",
        "ScopeAnalyzer",
    }
)

# Studio FX supporting Session/FXChain sidechain_trigger routing:
# stage_name -> (sidechain_param, sidechain_delivery)
_SIDECHAIN_STUDIO_FX: dict[str, tuple[str, str]] = {
    "SidechainComp": ("sidechain", "init_param"),
    "Pump3FX": ("sidechain", "process_kwarg"),
    "SpectralCompress": ("sidechain", "process_kwarg"),
    "ResonanceSuppressor": ("sidechain", "process_kwarg"),
}

# Studio FX whose ``bpm`` parameter follows Timeline.bpm unless explicitly overridden.
_TEMPO_CONTEXT_STUDIO_FX: frozenset[str] = frozenset(
    {
        "BeatRepeat",
        "BeatStretcher",
        "LuftpumpeFX",
        "Pump3FX",
        "Reverser",
        "SchluckaufFX",
        "Stutter",
        "TranceGate",
        "TuersteherFX",
    }
)


def _bandsalat_latency_samples(params: dict[str, Any]) -> int:
    if float(params.get("mix", 1.0)) <= 0.0:
        return 0
    oversample = int(params.get("oversample", 4))
    crunch = float(params.get("crunch", 0.3))
    os_extra = 5 if (crunch > 1e-4 and oversample > 1) else 0
    return 633 + os_extra


def _spindown_latency_samples(params: dict[str, Any]) -> int:
    if float(params.get("mix", 1.0)) <= 0.0:
        return 0
    return 306


# Deterministic 48 kHz impulse latencies for non-delay latency-introducing studio FX.
_STUDIO_FX_LATENCY: dict[str, int | Callable[[dict[str, Any]], int]] = {
    "BandsalatFX": _bandsalat_latency_samples,
    "Circulator": lambda p: 149 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "LadderFX": lambda p: 16 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "PitchLockFilter": lambda p: 25 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "Rotary": lambda p: 116 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "SpenseFX": lambda p: 190 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "SpindownFX": _spindown_latency_samples,
    "SplayFX": lambda p: 47 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "TapeWobble": lambda p: 314 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "TreatmentFX": lambda p: 154 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "VocodeBank": lambda p: 271 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "VoxmodFX": lambda p: 106 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "WarmLadder": lambda p: 16 if float(p.get("mix", 1.0)) > 0.0 else 0,
    "WhirligigFX": lambda p: 71 if float(p.get("mix", 1.0)) > 0.0 else 0,
}


def _import_studio_fx_module(mod_path: str) -> Any:
    """Lazily import one of the 9 PR #203 studio FX submodules using static imports."""
    if mod_path == "vibewhl.fx.aquanode_reverb_delay":
        from vibewhl.fx import aquanode_reverb_delay

        return aquanode_reverb_delay
    if mod_path == "vibewhl.fx.aquanode_filters_eq":
        from vibewhl.fx import aquanode_filters_eq

        return aquanode_filters_eq
    if mod_path == "vibewhl.fx.aquanode_mod_dynamics":
        from vibewhl.fx import aquanode_mod_dynamics

        return aquanode_mod_dynamics
    if mod_path == "vibewhl.fx.aquanode_spectral":
        from vibewhl.fx import aquanode_spectral

        return aquanode_spectral
    if mod_path == "vibewhl.fx.downspout_space_time":
        from vibewhl.fx import downspout_space_time

        return downspout_space_time
    if mod_path == "vibewhl.fx.downspout_filters_spectral":
        from vibewhl.fx import downspout_filters_spectral

        return downspout_filters_spectral
    if mod_path == "vibewhl.fx.downspout_dynamics_mix":
        from vibewhl.fx import downspout_dynamics_mix

        return downspout_dynamics_mix
    if mod_path == "vibewhl.fx.swtd_fx_space_color":
        from vibewhl.fx import swtd_fx_space_color

        return swtd_fx_space_color
    if mod_path == "vibewhl.fx.swtd_fx_dynamics_drive":
        from vibewhl.fx import swtd_fx_dynamics_drive

        return swtd_fx_dynamics_drive
    raise LookupValidationError(f"Unknown studio FX module {mod_path!r}")


def is_registered_studio_fx(stage_name: str | None) -> bool:
    """Return True if ``stage_name`` is one of the 160 registered PR #203 studio FX."""
    return bool(stage_name and stage_name in _STUDIO_FX_SPECS)


def check_non_processor_analyzer(target: Any) -> None:
    """Raise ``ParameterValidationError`` if ``target`` is a non-processor analyzer (e.g. ``EcoSee``)."""
    if isinstance(target, str):
        msg = _NON_PROCESSOR_ANALYZER_NAMES.get(target)
        if msg is not None:
            raise ParameterValidationError(msg)
        return
    cls = target if isinstance(target, type) else type(target)
    key = (getattr(cls, "__module__", ""), getattr(cls, "__name__", ""))
    msg = _NON_PROCESSOR_ANALYZERS.get(key)
    if msg is not None:
        raise ParameterValidationError(msg)


def resolve_studio_fx_stage_name(target: Any) -> str | None:
    """Return registered studio FX stage name for an instance or class without eager imports."""
    if isinstance(target, str):
        return target if target in _STUDIO_FX_SPECS else None
    cls = target if isinstance(target, type) else type(target)
    key = (getattr(cls, "__module__", ""), getattr(cls, "__name__", ""))
    return _STUDIO_FX_BY_QUALNAME.get(key)


def load_studio_fx_class(stage_name: str) -> type[Any]:
    """Lazily import and return the dataclass for a registered studio FX stage."""
    cached = _STUDIO_FX_CLASS_CACHE.get(stage_name)
    if cached is not None:
        return cached
    spec = _STUDIO_FX_SPECS.get(stage_name)
    if spec is None:
        raise LookupValidationError(f"Unknown studio FX stage {stage_name!r}")
    mod = _import_studio_fx_module(spec[0])
    cls: type[Any] = getattr(mod, stage_name)
    _STUDIO_FX_CLASS_CACHE[stage_name] = cls
    return cls


def _is_tuple_field(f: dataclasses.Field[Any]) -> bool:
    if isinstance(f.default, tuple):
        return True
    ann = str(f.type).strip()
    return ann.startswith(("tuple[", "Tuple[", "tuple ", "Tuple ")) or ann in (
        "tuple",
        "Tuple",
    )


def _tuple_element_kind(f: dataclasses.Field[Any]) -> str | None:
    if isinstance(f.default, tuple) and f.default:
        first = f.default[0]
        if isinstance(first, bool):
            return "bool"
        if isinstance(first, int):
            return "int"
        if isinstance(first, float):
            return "float"
        if isinstance(first, str):
            return "str"
    ann = str(f.type)
    if "int" in ann and "float" not in ann:
        return "int"
    if "float" in ann:
        return "float"
    return None


def coerce_studio_fx_params(
    cls: type[Any],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    """Coerce JSON-deserialized params (e.g. list -> tuple) for studio FX instantiation."""
    field_map = {f.name: f for f in dataclasses.fields(cls) if f.init}
    coerced: dict[str, Any] = {}
    for key, val in params.items():
        f = field_map.get(key)
        if f is not None and isinstance(val, (list, tuple)) and _is_tuple_field(f):
            elem_kind = _tuple_element_kind(f)
            if elem_kind == "int":
                coerced[key] = tuple(
                    int(x) if not isinstance(x, bool) else x for x in val
                )
            elif elem_kind == "float":
                coerced[key] = tuple(float(x) for x in val)
            else:
                coerced[key] = tuple(val)
        else:
            coerced[key] = val
    return coerced


def extract_studio_fx_params(instance: Any) -> dict[str, Any]:
    """Extract init=True dataclass fields from a studio FX instance (excluding init=False caches)."""
    params: dict[str, Any] = {}
    for f in dataclasses.fields(instance):
        if not f.init:
            continue
        val = getattr(instance, f.name)
        if isinstance(val, (np.integer, np.floating)):
            val = val.item()
        elif isinstance(val, tuple):
            val = tuple(
                v.item() if isinstance(v, (np.integer, np.floating)) else v for v in val
            )
        params[f.name] = val
    return params


def infer_studio_fx_explicit_params(
    stage_name: str,
    extracted_params: Mapping[str, Any],
    *,
    call_params: Mapping[str, Any] | None = None,
    from_instance: bool = True,
) -> set[str]:
    """Infer explicitly overridden parameter keys for a studio FX stage."""
    explicit: set[str] = set(call_params.keys()) if call_params else set()
    if from_instance:
        defaults = _STUDIO_FX_DEFAULTS.get(stage_name)
        if defaults:
            for k, v in extracted_params.items():
                if k in defaults and defaults[k] != v:
                    explicit.add(k)
    return explicit


def build_studio_fx_processor(
    stage_name: str,
    params: Mapping[str, Any],
) -> tuple[Any, bool]:
    """Lazily instantiate a registered studio FX class from parameter mapping."""
    cls = load_studio_fx_class(stage_name)
    coerced = coerce_studio_fx_params(cls, params)
    return cls(**coerced), False


def _make_studio_fx_factory(
    stage_name: str,
) -> Callable[[dict[str, Any]], tuple[Any, bool]]:
    def _factory(params: dict[str, Any]) -> tuple[Any, bool]:
        return build_studio_fx_processor(stage_name, params)

    return _factory


def register_studio_fx_stages(
    register_fn: Callable[[Any], Any],
    descriptor_cls: type[Any],
) -> None:
    """Register all 160 PR #203 studio FX stages with lazy descriptor factories."""
    for stage_name, (
        _mod_path,
        category,
        description,
        presets,
        has_internal_mix,
    ) in _STUDIO_FX_SPECS.items():
        sc_meta = _SIDECHAIN_STUDIO_FX.get(stage_name)
        has_tempo = stage_name in _TEMPO_CONTEXT_STUDIO_FX
        register_fn(
            descriptor_cls(
                name=stage_name,
                factory=_make_studio_fx_factory(stage_name),
                defaults=dict(_STUDIO_FX_DEFAULTS.get(stage_name, {})),
                param_ranges=dict(_STUDIO_FX_RANGES.get(stage_name, {})),
                category=category,
                tags=(category, "studio-fx"),
                description=description,
                presets=presets,
                has_internal_mix=has_internal_mix,
                supports_sidechain_context=sc_meta is not None,
                sidechain_param=sc_meta[0] if sc_meta is not None else None,
                sidechain_delivery=sc_meta[1] if sc_meta is not None else "init_param",
                supports_tempo_context=has_tempo,
                tempo_param="bpm" if has_tempo else None,
                stream_safe=stage_name in _STREAM_SAFE_STUDIO_FX,
                latency_samples=_STUDIO_FX_LATENCY.get(stage_name, 0),
                dispatch_mode="studio_fx",
            )
        )
