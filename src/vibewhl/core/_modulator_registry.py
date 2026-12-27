"""Unified declarative registry and allowlisted serializer for all 29 built-in modulators."""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from vibewhl.core.errors import ParameterValidationError, TypeValidationError


@dataclass(frozen=True)
class ModulatorDescriptor:
    """Declarative metadata for one built-in modulation source class."""

    name: str
    module_path: str
    category: str
    tags: tuple[str, ...]


_MODULATOR_SPECS: tuple[ModulatorDescriptor, ...] = (
    # 14 core modulators (vibewhl.core.modulation)
    ModulatorDescriptor(
        "LFO",
        "vibewhl.core.modulation",
        "oscillator",
        ("modulator", "lfo", "oscillator", "tempo_sync"),
    ),
    ModulatorDescriptor(
        "EnvelopeFollower",
        "vibewhl.core.modulation",
        "audio_reactive",
        ("modulator", "envelope", "sidechain", "audio"),
    ),
    ModulatorDescriptor(
        "ADSRModulator",
        "vibewhl.core.modulation",
        "envelope",
        ("modulator", "adsr", "envelope", "gate"),
    ),
    ModulatorDescriptor(
        "StepModulator",
        "vibewhl.core.modulation",
        "sequencer",
        ("modulator", "step", "sequencer", "rhythm"),
    ),
    ModulatorDescriptor(
        "MacroKnob",
        "vibewhl.core.modulation",
        "control",
        ("modulator", "macro", "control"),
    ),
    ModulatorDescriptor(
        "VelocityModulator",
        "vibewhl.core.modulation",
        "note",
        ("modulator", "velocity", "note"),
    ),
    ModulatorDescriptor(
        "KeytrackModulator",
        "vibewhl.core.modulation",
        "note",
        ("modulator", "keytrack", "pitch", "note"),
    ),
    ModulatorDescriptor(
        "ExpressionModulator",
        "vibewhl.core.modulation",
        "note",
        ("modulator", "mpe", "expression", "note"),
    ),
    ModulatorDescriptor(
        "NoteRandomModulator",
        "vibewhl.core.modulation",
        "note",
        ("modulator", "random", "note"),
    ),
    ModulatorDescriptor(
        "MSEGModulator",
        "vibewhl.core.modulation",
        "envelope",
        ("modulator", "mseg", "curve", "envelope"),
    ),
    ModulatorDescriptor(
        "SmoothRandomModulator",
        "vibewhl.core.modulation",
        "random",
        ("modulator", "random", "smooth", "drift"),
    ),
    ModulatorDescriptor(
        "MathCombinerModulator",
        "vibewhl.core.modulation",
        "combiner",
        ("modulator", "math", "combiner", "routing"),
    ),
    ModulatorDescriptor(
        "SlewModulator",
        "vibewhl.core.modulation",
        "utility",
        ("modulator", "slew", "smooth", "lag"),
    ),
    ModulatorDescriptor(
        "QuantizeModulator",
        "vibewhl.core.modulation",
        "utility",
        ("modulator", "quantize", "stepped", "sample_hold"),
    ),
    # 13 Aquanode modular CV/LFO/EG modulators (vibewhl.core.aquanode_modular)
    ModulatorDescriptor(
        "SkewLFO",
        "vibewhl.core.aquanode_modular",
        "oscillator",
        ("modulator", "lfo", "skew", "aquanode", "cv"),
    ),
    ModulatorDescriptor(
        "DrawLFO",
        "vibewhl.core.aquanode_modular",
        "oscillator",
        ("modulator", "lfo", "drawable", "aquanode", "cv"),
    ),
    ModulatorDescriptor(
        "RandomSweep",
        "vibewhl.core.aquanode_modular",
        "random",
        ("modulator", "random", "sweep", "aquanode", "cv"),
    ),
    ModulatorDescriptor(
        "DXEnvelope",
        "vibewhl.core.aquanode_modular",
        "envelope",
        ("modulator", "envelope", "dx7", "aquanode", "cv"),
    ),
    ModulatorDescriptor(
        "DXPitchEG",
        "vibewhl.core.aquanode_modular",
        "envelope",
        ("modulator", "envelope", "pitch", "dx7", "aquanode", "cv"),
    ),
    ModulatorDescriptor(
        "AnalogEG",
        "vibewhl.core.aquanode_modular",
        "envelope",
        ("modulator", "envelope", "adsr", "analog", "aquanode", "cv"),
    ),
    ModulatorDescriptor(
        "CurveCV",
        "vibewhl.core.aquanode_modular",
        "envelope",
        ("modulator", "curve", "mseg", "aquanode", "cv"),
    ),
    ModulatorDescriptor(
        "SlewLimiter",
        "vibewhl.core.aquanode_modular",
        "utility",
        ("modulator", "slew", "lag", "aquanode", "cv"),
    ),
    ModulatorDescriptor(
        "PitchQuantizer",
        "vibewhl.core.aquanode_modular",
        "utility",
        ("modulator", "quantize", "pitch", "scale", "aquanode", "cv"),
    ),
    ModulatorDescriptor(
        "SampleAndHold",
        "vibewhl.core.aquanode_modular",
        "utility",
        ("modulator", "sample_hold", "stepped", "aquanode", "cv"),
    ),
    ModulatorDescriptor(
        "StateMorph",
        "vibewhl.core.aquanode_modular",
        "control",
        ("modulator", "morph", "macro", "aquanode", "cv"),
    ),
    ModulatorDescriptor(
        "StateMorphModulator",
        "vibewhl.core.aquanode_modular",
        "control",
        ("modulator", "morph", "macro", "aquanode", "cv"),
    ),
    ModulatorDescriptor(
        "AquanodeModularPatchModulator",
        "vibewhl.core.aquanode_modular",
        "modular",
        ("modulator", "modular", "patch", "aquanode", "cv"),
    ),
    # 2 SWTD Eurorack CV modulators (vibewhl.core.swtd_control)
    ModulatorDescriptor(
        "V0ltControl",
        "vibewhl.core.swtd_control",
        "cv",
        ("modulator", "cv", "eurorack", "swtd", "v0lt"),
    ),
    ModulatorDescriptor(
        "V0ltJackModulator",
        "vibewhl.core.swtd_control",
        "cv",
        ("modulator", "cv", "eurorack", "jack", "swtd", "v0lt"),
    ),
)

MODULATOR_REGISTRY: dict[str, ModulatorDescriptor] = {
    spec.name: spec for spec in _MODULATOR_SPECS
}

_MODULATOR_CLASS_CACHE: dict[str, type[Any]] = {}


def load_modulator_class(name: str) -> type[Any]:
    """Load an allowlisted built-in modulator class by registered name."""
    cached = _MODULATOR_CLASS_CACHE.get(name)
    if cached is not None:
        return cached
    spec = MODULATOR_REGISTRY.get(name)
    if spec is None:
        raise ParameterValidationError(
            f"Unknown or non-allowlisted modulator class {name!r}."
        )
    if spec.module_path == "vibewhl.core.modulation":
        from vibewhl.core import modulation as mod
    elif spec.module_path == "vibewhl.core.aquanode_modular":
        from vibewhl.core import aquanode_modular as mod  # type: ignore[no-redef]
    elif spec.module_path == "vibewhl.core.swtd_control":
        from vibewhl.core import swtd_control as mod  # type: ignore[no-redef]
    else:
        raise ParameterValidationError(
            f"Unsupported modulator module {spec.module_path!r} for {name!r}."
        )
    cls: type[Any] = getattr(mod, name)
    _MODULATOR_CLASS_CACHE[name] = cls
    return cls


def _to_json_value(val: Any, *, _depth: int = 0) -> tuple[bool, Any]:
    """Convert a modulator parameter value into a strict JSON-safe representation."""
    if _depth > 8:
        return False, None
    if val is None or isinstance(val, (bool, str)):
        return True, val
    if isinstance(val, (int, np.integer)):
        return True, int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not np.isfinite(fval):
            return False, None
        return True, fval
    if isinstance(val, np.ndarray):
        if val.ndim > 2 or val.size > 4096:
            return False, None
        return True, val.tolist()
    if isinstance(val, (list, tuple)):
        items: list[Any] = []
        for elem in val:
            ok, enc = _to_json_value(elem, _depth=_depth + 1)
            if not ok:
                return False, None
            items.append(enc)
        return True, items
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        for k, v in val.items():
            if not isinstance(k, str):
                return False, None
            ok, enc = _to_json_value(v, _depth=_depth + 1)
            if not ok:
                return False, None
            out[k] = enc
        return True, out
    # Allowlisted nested modulator
    nested = serialize_modulator(val, _depth=_depth + 1)
    if nested is not None:
        return True, {"__modulator__": nested}
    # V0ltJackConfig dataclass
    if (
        dataclasses.is_dataclass(val)
        and type(val).__name__ == "V0ltJackConfig"
        and type(val).__module__ == "vibewhl.core.swtd_control"
    ):
        j_dict: dict[str, Any] = {}
        for f in dataclasses.fields(val):
            if not f.init:
                continue
            ok, enc = _to_json_value(getattr(val, f.name), _depth=_depth + 1)
            if not ok:
                return False, None
            j_dict[f.name] = enc
        return True, {"__v0lt_jack__": j_dict}
    return False, None


def serialize_modulator(obj: Any, *, _depth: int = 0) -> dict[str, Any] | None:
    """Serialize an allowlisted built-in modulator to a JSON-safe dict, or ``None`` if unsupported."""
    if _depth > 8 or obj is None:
        return None
    cls = type(obj)
    name = cls.__name__
    spec = MODULATOR_REGISTRY.get(name)
    if spec is None or cls.__module__ != spec.module_path:
        return None
    # AquanodeModularPatchModulator wraps a live node-cable graph not represented here.
    if name == "AquanodeModularPatchModulator":
        return None

    sig = inspect.signature(cls.__init__)
    params: dict[str, Any] = {}
    for pname, param in sig.parameters.items():
        if pname == "self" or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        # Skip alias properties (e.g. StepModulator.values, LFO.shape/freq_hz/unipolar)
        if isinstance(getattr(cls, pname, None), property):
            continue
        # Skip alias-only kwargs that are not stored as instance attributes
        if not hasattr(obj, pname):
            continue
        raw_val = getattr(obj, pname)
        # Special case: MacroKnob stores `value` as scalar or AutomationLane; skip non-JSON routes
        if name == "MacroKnob" and pname in ("routes", "targets"):
            continue
        ok, enc = _to_json_value(raw_val, _depth=_depth + 1)
        if not ok:
            return None
        params[pname] = enc

    return {"class": name, "params": params}


def _from_json_value(val: Any, *, _depth: int = 0) -> Any:
    if _depth > 8:
        raise ParameterValidationError("Modulator sidecar nesting depth exceeded.")
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, list):
        return [_from_json_value(item, _depth=_depth + 1) for item in val]
    if isinstance(val, Mapping):
        if "__modulator__" in val and len(val) == 1:
            inner = val["__modulator__"]
            if not isinstance(inner, Mapping):
                raise TypeValidationError("Nested '__modulator__' must be an object.")
            return deserialize_modulator(inner, _depth=_depth + 1)
        if "__v0lt_jack__" in val and len(val) == 1:
            j_raw = val["__v0lt_jack__"]
            if not isinstance(j_raw, Mapping):
                raise TypeValidationError("Nested '__v0lt_jack__' must be an object.")
            from vibewhl.core.swtd_control import V0ltJackConfig

            j_kwargs = {
                str(k): _from_json_value(v, _depth=_depth + 1) for k, v in j_raw.items()
            }
            if "calibration" in j_kwargs and isinstance(j_kwargs["calibration"], list):
                j_kwargs["calibration"] = tuple(
                    (float(p[0]), float(p[1])) for p in j_kwargs["calibration"]
                )
            return V0ltJackConfig(**j_kwargs)
        return {str(k): _from_json_value(v, _depth=_depth + 1) for k, v in val.items()}
    raise TypeValidationError(
        f"Unsupported JSON value type in modulator sidecar: {type(val).__name__}"
    )


def deserialize_modulator(data: Mapping[str, Any], *, _depth: int = 0) -> Any:
    """Validate and reconstruct an allowlisted built-in modulator from sidecar JSON."""
    if not isinstance(data, Mapping):
        raise TypeValidationError("Modulator entry must be a JSON object.")
    cls_name = data.get("class")
    if not isinstance(cls_name, str) or cls_name not in MODULATOR_REGISTRY:
        raise ParameterValidationError(
            f"Unknown or non-allowlisted modulator class {cls_name!r} in sidecar."
        )
    raw_params = data.get("params", {})
    if not isinstance(raw_params, Mapping):
        raise TypeValidationError(
            f"Modulator '{cls_name}' params must be a JSON object."
        )
    cls = load_modulator_class(cls_name)
    sig = inspect.signature(cls.__init__)
    allowed_params = {
        pname
        for pname, p in sig.parameters.items()
        if pname != "self"
        and p.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }
    kwargs: dict[str, Any] = {}
    for k, v in raw_params.items():
        if not isinstance(k, str) or k not in allowed_params:
            raise ParameterValidationError(
                f"Unknown parameter {k!r} for modulator class {cls_name!r}."
            )
        decoded = _from_json_value(v, _depth=_depth + 1)
        if (
            k == "points"
            and cls_name in ("MSEGModulator", "CurveCV")
            and isinstance(decoded, list)
        ):
            decoded = [(float(pt[0]), float(pt[1])) for pt in decoded]
        kwargs[k] = decoded
    return cls(**kwargs)
