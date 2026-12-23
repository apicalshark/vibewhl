"""Lossless ``FXChain`` <-> ``Preset`` serialization and allowlisted builders.

Lives in Layer 2 (`vibewhl.fx.presets`) so `fx` and `instruments` (e.g.
`DrumKit` pad FX) can serialize and reconstruct FX chains without pulling
`fx` into Layer 1 (`vibewhl.core.presets`).
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from vibewhl.core.presets import FXStageSpec, Preset
from vibewhl.fx.chain import (
    ALLOWED_PRESET_STAGES,
    FX_STAGE_REGISTRY,
    FXChain,
)
from vibewhl.fx.master import MasterLook

__all__ = [
    "_build_chain_from_specs",
    "_fx_chain_to_specs",
    "build_fx_chain_from_preset",
    "fx_chain_to_specs",
    "preset_from_fx_chain",
]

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

    if stage_type == "convolution_reverb" and validated.get("ir_path") is not None:
        raise ValueError(
            f"Disallowed parameter 'ir_path' for FXChain stage 'convolution_reverb' in preset '{preset_name}'; "
            "use 'preset' or 'ir_name' instead."
        )

    sig = inspect.signature(method)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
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
    if isinstance(value, FXChain):
        return [spec.model_dump() for spec in fx_chain_to_specs(value)]
    if isinstance(value, (list, tuple)):
        return [_serialize_stage_value(v, stage_name, key) for v in value]
    if isinstance(value, dict):
        return {str(k): _serialize_stage_value(v, stage_name, key) for k, v in value.items()}
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    raise ValueError(
        f"Cannot serialize parameter '{key}' of FXChain stage '{stage_name}' "
        f"(unsupported type {type(value).__name__}) to JSON preset."
    )


def fx_chain_to_specs(chain: FXChain) -> list[FXStageSpec]:
    """Serialize an ``FXChain``'s registered stages into ``FXStageSpec`` entries."""
    specs: list[FXStageSpec] = []
    for stage in chain.stages:
        stage_type = stage.method_name
        if not stage_type or stage_type not in FX_STAGE_REGISTRY:
            raise ValueError(
                f"Cannot serialize unregistered FXChain stage '{stage.name}' to Preset. "
                "Use registered declarative FXChain stage methods."
            )
        serialized_params = {
            k: _serialize_stage_value(v, stage_type, k) for k, v in stage.params.items()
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


_fx_chain_to_specs = fx_chain_to_specs


def preset_from_fx_chain(
    chain: FXChain,
    name: str = "fx_chain",
    *,
    tags: list[str] | None = None,
) -> Preset:
    """Capture an ``FXChain`` as a lossless, JSON round-trippable ``kind='fx_chain'`` Preset."""
    return Preset(
        name=name,
        kind="fx_chain",
        tags=list(tags or []),
        effects=fx_chain_to_specs(chain),
    )


def _build_chain_from_specs(specs: list[FXStageSpec], preset_name: str) -> FXChain:
    chain = FXChain()
    for stage in specs:
        stage_type = stage.type
        if stage_type == "parallel":
            raw_chains = stage.params.get("chains", [])
            rebuilt_branches: list[FXChain | None] = []
            for branch in raw_chains:
                if branch is None:
                    rebuilt_branches.append(None)
                elif isinstance(branch, FXChain):
                    rebuilt_branches.append(branch)
                elif isinstance(branch, list):
                    branch_specs = [
                        FXStageSpec.model_validate(item) if isinstance(item, dict) else item
                        for item in branch
                    ]
                    rebuilt_branches.append(_build_chain_from_specs(branch_specs, preset_name))
                else:
                    raise ValueError(
                        f"Unsupported parallel branch entry in preset '{preset_name}': {type(branch).__name__}"
                    )
            chain.parallel(
                rebuilt_branches,
                weights=stage.params.get("weights"),
                enabled=stage.enabled,
                mix=stage.mix,
            )
            continue

        # Security allowlist: only registered FX_STAGE_REGISTRY stages are permitted.
        if (
            not isinstance(stage_type, str)
            or stage_type.startswith("_")
            or stage_type not in FX_STAGE_REGISTRY
            or (stage_type not in ALLOWED_PRESET_STAGES and stage_type not in FX_STAGE_REGISTRY)
        ):
            valid = ", ".join(sorted(FX_STAGE_REGISTRY))
            raise ValueError(
                f"Unknown or disallowed FXChain stage '{stage_type}' in preset '{preset_name}'. "
                f"Supported stages: {valid}"
            )
        method = getattr(chain, stage_type)
        params = _validate_stage_params(stage_type, method, stage.params, preset_name)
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
