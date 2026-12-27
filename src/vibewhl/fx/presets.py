"""Lossless ``FXChain`` <-> ``Preset`` serialization and allowlisted builders.

Lives in Layer 2 (`vibewhl.fx.presets`) so `fx` and `instruments` (e.g.
`DrumKit` pad FX) can serialize and reconstruct FX chains without pulling
`fx` into Layer 1 (`vibewhl.core.presets`).
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.presets import FXStageSpec, Preset
from vibewhl.fx._descriptors import _check_disallowed_preset_stage_params
from vibewhl.fx.chain import (
    ALLOWED_PRESET_STAGES,
    FX_STAGE_REGISTRY,
    FXChain,
)
from vibewhl.fx.master import MasterLook

__all__ = [
    "_build_chain_from_specs",
    "_fx_chain_to_specs",
    "build_effect_rack_from_preset",
    "build_fx_chain_from_preset",
    "fx_chain_to_specs",
    "preset_from_effect_rack",
    "preset_from_fx_chain",
]


@dataclass(frozen=True)
class _BranchFieldSpec:
    """Declarative descriptor for nested `FXChain` branch fields on rack FX stages."""

    kind: Literal["single", "list"]
    required_non_empty: bool = False


_NESTED_BRANCH_STAGE_FIELDS: dict[str, dict[str, _BranchFieldSpec]] = {
    "parallel": {"chains": _BranchFieldSpec("list", required_non_empty=True)},
    "frequency_split": {"chains": _BranchFieldSpec("list", required_non_empty=False)},
    "mid_side": {
        "mid_chain": _BranchFieldSpec("single"),
        "side_chain": _BranchFieldSpec("single"),
    },
}


def _rebuild_branch_entry(
    branch: Any, preset_name: str, stage_type: str
) -> FXChain | None:
    """Recursively rebuild a serialized branch entry into an `FXChain | None`."""
    if branch is None:
        return None
    if isinstance(branch, FXChain):
        return branch
    if isinstance(branch, list):
        branch_specs = [
            FXStageSpec.model_validate(item) if isinstance(item, dict) else item
            for item in branch
        ]
        return _build_chain_from_specs(branch_specs, preset_name)
    raise ValueError(
        f"Unsupported {stage_type} branch entry in preset '{preset_name}': {type(branch).__name__}"
    )


_STAGE_WRAPPER_PARAMS: frozenset[str] = frozenset({"enabled", "stage_mix", "mix"})


def _is_json_safe(value: Any) -> bool:
    """Return True if ``value`` is composed solely of JSON-safe primitives/containers."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_json_safe(item) for item in value)
    if isinstance(value, Mapping):
        return all(isinstance(k, str) and _is_json_safe(v) for k, v in value.items())
    return False


def _validate_stage_params(
    stage_type: str,
    method: Any,
    params: Any,
    preset_name: str,
) -> dict[str, Any]:
    """Validate that preset FX stage params are JSON-safe and accepted by ``method``."""
    if not isinstance(params, Mapping):
        raise TypeError(
            f"Invalid params for FXChain stage '{stage_type}' in preset '{preset_name}': expected a mapping."
        )
    validated: dict[str, Any] = {}
    for key, value in params.items():
        if not isinstance(key, str):
            raise TypeError(
                f"Invalid parameter name {key!r} for FXChain stage '{stage_type}' in preset '{preset_name}'."
            )
        if not _is_json_safe(value):
            raise ValueError(
                f"Non-JSON-safe parameter '{key}' for FXChain stage '{stage_type}' in preset '{preset_name}'."
            )
        validated[key] = value

    _check_disallowed_preset_stage_params(
        stage_type, validated, preset_name=preset_name
    )

    sig = inspect.signature(method)
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if not has_var_kw:
        accepted = set(sig.parameters) | _STAGE_WRAPPER_PARAMS
        unknown = sorted(set(validated) - accepted)
        if unknown:
            raise ValueError(
                f"Unexpected parameter(s) {unknown} for FXChain stage '{stage_type}' in preset '{preset_name}'."
            )
    return validated


def _serialize_stage_value(value: Any, stage_name: str, key: str) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, MasterLook):
        return value.name
    if isinstance(value, AudioBuffer):
        if stage_name == "match_eq" and key == "reference":
            from vibewhl.fx.linear_eq import extract_match_eq_profile

            return extract_match_eq_profile(value)
        raise ValueError(
            f"Cannot serialize AudioBuffer parameter '{key}' of FXChain stage '{stage_name}' to JSON preset."
        )
    if isinstance(value, FXChain):
        return [spec.model_dump() for spec in _fx_chain_to_specs(value)]
    if isinstance(value, (list, tuple)):
        return [_serialize_stage_value(v, stage_name, key) for v in value]
    if isinstance(value, dict):
        return {
            str(k): _serialize_stage_value(v, stage_name, key) for k, v in value.items()
        }
    import dataclasses

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _serialize_stage_value(
                getattr(value, f.name), stage_name, f"{key}.{f.name}"
            )
            for f in dataclasses.fields(value)
        }
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    raise ValueError(
        f"Cannot serialize parameter '{key}' of FXChain stage '{stage_name}' "
        f"(unsupported type {type(value).__name__}) to JSON preset."
    )


def _fx_chain_to_specs(chain: FXChain) -> list[FXStageSpec]:
    specs: list[FXStageSpec] = []
    for stage in chain.stages:
        stage_type = stage.method_name
        if not stage_type or stage_type not in FX_STAGE_REGISTRY:
            raise ValueError(
                f"Cannot serialize unregistered FXChain stage '{stage.name}' to Preset. "
                "Use registered declarative FXChain stage methods."
            )
        if getattr(stage.processor, "_is_fx_container_stage", False) and hasattr(
            stage.processor, "to_preset"
        ):
            rack_preset = stage.processor.to_preset(name=stage.name)
            serialized_params: dict[str, Any] = {
                "rack": rack_preset.model_dump(mode="json")
            }
        else:
            serialized_params = {
                k: _serialize_stage_value(v, stage_type, k)
                for k, v in stage.params.items()
            }
        specs.append(
            FXStageSpec(
                type=stage_type,
                params=serialized_params,
                enabled=bool(stage.enabled),
                mix=float(stage.mix),
            )
        )
    return specs


def preset_from_fx_chain(
    chain: Any,
    name: str = "fx_chain",
    *,
    tags: list[str] | None = None,
) -> Preset:
    """Capture an ``FXChain`` (or ``AudioEffectRack``) as a lossless JSON ``Preset``."""
    if getattr(chain, "_is_audio_effect_rack", False):
        chain = FXChain().effect_rack(chain)
    return Preset(
        name=name,
        kind="fx_chain",
        tags=list(tags or []),
        effects=_fx_chain_to_specs(chain),
    )


def preset_from_effect_rack(
    rack: Any,
    name: str = "effect_rack",
    *,
    tags: list[str] | None = None,
) -> Preset:
    """Capture an ``AudioEffectRack`` as a lossless ``kind='audio_effect_rack'`` ``Preset``."""
    from vibewhl.core.errors import TypeValidationError
    from vibewhl.fx.effect_rack import AudioEffectRack

    if not isinstance(rack, AudioEffectRack):
        raise TypeValidationError(
            f"preset_from_effect_rack() expects AudioEffectRack, got {type(rack).__name__}"
        )
    return rack.to_preset(name=name, tags=tags)


def build_effect_rack_from_preset(preset: Preset) -> Any:
    """Reconstruct an ``AudioEffectRack`` from an ``audio_effect_rack`` ``Preset``."""
    from vibewhl.core.errors import ParameterValidationError
    from vibewhl.fx.effect_rack import AudioEffectRack

    if preset.kind not in ("audio_effect_rack", "effect_rack"):
        raise ParameterValidationError(
            f"build_effect_rack_from_preset() requires kind='audio_effect_rack', got '{preset.kind}'"
        )
    return AudioEffectRack.from_preset(preset)


def _build_chain_from_specs(specs: list[FXStageSpec], preset_name: str) -> FXChain:
    chain = FXChain()
    for stage in specs:
        stage_type = stage.type
        # Security allowlist: only registered FX_STAGE_REGISTRY stages are permitted.
        if (
            not isinstance(stage_type, str)
            or stage_type.startswith("_")
            or stage_type not in FX_STAGE_REGISTRY
            or (
                stage_type not in ALLOWED_PRESET_STAGES
                and stage_type not in FX_STAGE_REGISTRY
            )
        ):
            valid = ", ".join(sorted(FX_STAGE_REGISTRY))
            raise ValueError(
                f"Unknown or disallowed FXChain stage '{stage_type}' in preset '{preset_name}'. "
                f"Supported stages: {valid}"
            )
        desc = FX_STAGE_REGISTRY[stage_type]
        if desc.dispatch_mode == "studio_fx":
            from vibewhl.fx._studio_registry import load_studio_fx_class

            studio_cls = load_studio_fx_class(stage_type)
            studio_params = _validate_stage_params(
                stage_type, studio_cls, stage.params, preset_name
            )
            before = len(chain.stages)
            try:
                chain.studio_fx(stage_type, **studio_params)
            except (TypeError, ValueError, FileNotFoundError) as exc:
                from vibewhl.core.errors import ParameterValidationError

                raise ParameterValidationError(
                    f"Invalid parameters for FXChain stage '{stage_type}' "
                    f"in preset '{preset_name}': {exc}"
                ) from exc
            for slot in chain.stages[before:]:
                if "enabled" not in studio_params:
                    slot.enabled = bool(stage.enabled)
                if "stage_mix" not in studio_params:
                    slot.mix = float(stage.mix)
            continue
        method = getattr(chain, stage_type)
        if (
            stage_type == "effect_rack"
            and isinstance(stage.params, Mapping)
            and ("rack" in stage.params or "rack_preset" in stage.params)
        ):
            from vibewhl.fx.effect_rack import AudioEffectRack as _AudioEffectRack

            raw_rack = stage.params.get("rack", stage.params.get("rack_preset"))
            if isinstance(raw_rack, _AudioEffectRack):
                rack_inst = raw_rack.clone()
            elif isinstance(raw_rack, Preset):
                rack_inst = _AudioEffectRack.from_preset(raw_rack)
            else:
                rack_preset_obj = Preset.model_validate(raw_rack)
                rack_inst = _AudioEffectRack.from_preset(rack_preset_obj)
            params: dict[str, Any] = {"rack": rack_inst}
        else:
            branch_fields = _NESTED_BRANCH_STAGE_FIELDS.get(stage_type)
            if branch_fields is not None:
                if not isinstance(stage.params, Mapping):
                    raise TypeError(
                        f"Invalid params for FXChain stage '{stage_type}' in preset '{preset_name}': expected a mapping."
                    )
                sanitized_for_validation = dict(stage.params)
                rebuilt_branch_values: dict[str, Any] = {}
                for field_name, field_spec in branch_fields.items():
                    if field_name not in stage.params:
                        continue
                    raw_val = stage.params[field_name]
                    sanitized_for_validation[field_name] = None
                    if field_spec.kind == "list":
                        if raw_val is None:
                            if field_spec.required_non_empty:
                                raise ValueError(
                                    f"Invalid parameters for FXChain stage '{stage_type}' in preset '{preset_name}': "
                                    f"'{field_name}' must be a non-empty list."
                                )
                            rebuilt_branch_values[field_name] = None
                        elif isinstance(raw_val, list):
                            if field_spec.required_non_empty and not raw_val:
                                raise ValueError(
                                    f"Invalid parameters for FXChain stage '{stage_type}' in preset '{preset_name}': "
                                    f"'{field_name}' must be a non-empty list."
                                )
                            rebuilt_branch_values[field_name] = [
                                _rebuild_branch_entry(branch, preset_name, stage_type)
                                for branch in raw_val
                            ]
                        else:
                            raise ValueError(
                                f"Invalid parameters for FXChain stage '{stage_type}' in preset '{preset_name}': "
                                f"'{field_name}' must be a list."
                            )
                    else:
                        rebuilt_branch_values[field_name] = _rebuild_branch_entry(
                            raw_val, preset_name, stage_type
                        )
                params = _validate_stage_params(
                    stage_type, method, sanitized_for_validation, preset_name
                )
                params.update(rebuilt_branch_values)
            else:
                params = _validate_stage_params(
                    stage_type, method, stage.params, preset_name
                )
        before = len(chain.stages)
        try:
            method(**params)
        except (TypeError, ValueError, FileNotFoundError) as exc:
            raise ValueError(
                f"Invalid parameters for FXChain stage '{stage_type}' "
                f"in preset '{preset_name}': {exc}"
            ) from exc
        for slot in chain.stages[before:]:
            if "enabled" not in params:
                slot.enabled = bool(stage.enabled)
            if "stage_mix" not in params:
                slot.mix = float(stage.mix)
    return chain


def build_fx_chain_from_preset(preset: Preset) -> FXChain:
    """Instantiate an `FXChain` from a preset's `effects` list, preserving enabled and mix."""
    return _build_chain_from_specs(preset.effects, preset.name)


fx_chain_to_specs = _fx_chain_to_specs
