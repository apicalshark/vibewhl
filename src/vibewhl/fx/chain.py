"""Chainable studio FX wrapping Pedalboard and DawDreamer Faust DSP."""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from pedalboard import (
    BrickwallLimiter,
    Chorus,
    Compressor,
    Delay,
    Distortion,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    LowpassFilter,
    LowShelfFilter,
    NoiseGate,
    PeakFilter,
    Phaser,
    PitchShift,
    Reverb,
)

from vibewhl.core._chain_protocol import StageChainMixin
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.presets import (
    register_fx_stage_validator as _register_fx_stage_validator,
)
from vibewhl.core.validation import ValidationIssue
from vibewhl.fx._builders import _FXChainBuildersMixin
from vibewhl.fx._descriptors import (
    _NON_STAGE_METHODS,
    _ORIGINAL_METHODS,
    FX_STAGE_REGISTRY,
    FXStageDescriptor,
    _DualStageDescriptor,
    _register_builtin_stages,
    _validate_fx_stage_spec,
    _wrap_stage_methods,
    register_fx_stage,
)
from vibewhl.fx._processing import _FXChainProcessingMixin
from vibewhl.fx._stage import (
    FXStage,
    _capture_plugin_config,
    _rebuild_plugin,
    _validate_plugin_param,
)
from vibewhl.fx._stage_meta import (
    _OPTIONAL_PARAM_DEFAULTS,
    _PARAM_ALIASES,
    _PLUGIN_ATTR_MAP,
    ParallelFX,
)
from vibewhl.fx._stage_ops import _FXChainStageOpsMixin

_DEPRECATED_ALIAS_TARGETS: dict[str, str] = {
    "set_stage_enabled": "set_enabled",
    "set_stage_mix": "set_mix",
    "configure_stage": "set_stage",
    "modulate": "modulate_param",
    "add_param_modulation": "modulate_param",
    "automate_param": "modulate_param",
}
_DEPRECATED_FXCHAIN_ALIASES: frozenset[str] = frozenset(
    {"reorder_stage", "bypass_stage", *_DEPRECATED_ALIAS_TARGETS}
)


class _FXChainMeta(type):
    """Metaclass hiding deprecated FXChain aliases from ``dir(FXChain)``."""

    def __dir__(cls) -> list[str]:
        return sorted(set(super().__dir__()) - _DEPRECATED_FXCHAIN_ALIASES)


class FXChain(
    _FXChainBuildersMixin,
    _FXChainProcessingMixin,
    _FXChainStageOpsMixin,
    StageChainMixin,
    metaclass=_FXChainMeta,
):
    """Fluent, ordered studio FX chain operating on canonical AudioBuffers."""

    def __init__(self) -> None:
        # ``_stages`` contains FXStage wrappers around plugins/callables.
        self._stages: list[FXStage] = []
        self._param_modulations: list[dict[str, Any]] = []

    def clone(self) -> FXChain:
        """Return an independent deep copy of this FXChain with isolated DSP state."""
        return copy.deepcopy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> FXChain:
        cloned = type(self)()
        memo[id(self)] = cloned
        cloned._stages = [copy.deepcopy(stage, memo) for stage in self._stages]
        cloned._param_modulations = copy.deepcopy(self._param_modulations, memo)
        return cloned

    @classmethod
    def stage_method_names(cls) -> frozenset[str]:
        """Return the read-only allowlist of public FX stage method names."""
        return ALLOWED_PRESET_STAGES

    def validate(self, *, location: str = "fx") -> list[ValidationIssue]:
        """Preflight-validate all stages and nested racks without running DSP."""
        issues: list[ValidationIssue] = []
        for idx, stage in enumerate(self._stages):
            if not isinstance(stage, FXStage):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_fx_stage",
                        location=f"{location}.stages[{idx}]",
                        message=(
                            f"FXChain stage[{idx}] must be an FXStage, "
                            f"got {type(stage).__name__}."
                        ),
                        hint="Add stages via FXChain fluent methods, add_processor(), or add_stage().",
                    )
                )
                continue
            issues.extend(
                stage.validate(location=f"{location}.stages[{idx}]({stage.name})")
            )
        return issues

    def _infer_name(self, processor: Any) -> str:
        mapping = {
            HighpassFilter: "highpass",
            LowpassFilter: "lowpass",
            PeakFilter: "peak_eq",
            LowShelfFilter: "low_shelf",
            HighShelfFilter: "high_shelf",
            Compressor: "compressor",
            NoiseGate: "noise_gate",
            BrickwallLimiter: "limiter",
            Chorus: "chorus",
            Delay: "delay",
            Reverb: "reverb",
            Distortion: "distortion",
            Gain: "gain",
            PitchShift: "pitch_shift",
            Phaser: "phaser",
        }
        for cls, name in mapping.items():
            if isinstance(processor, cls):
                return name
        nm = getattr(processor, "__name__", None)
        if nm and nm != "<lambda>":
            return str(nm)
        return type(processor).__name__

    def add_processor(
        self,
        processor: Any,
        *,
        enabled: bool = True,
        mix: float = 1.0,
        name: str | None = None,
    ) -> FXChain:
        """Append an external ``pedalboard`` DSP processor to this FX Chain."""
        params: dict[str, Any] = {}
        for attr in dir(processor):
            if attr.startswith("_") or attr in ("is_effect", "is_instrument"):
                continue
            try:
                value = getattr(processor, attr)
            except Exception:  # noqa: BLE001 - properties may raise on probe
                value = None
            if isinstance(
                value, (int, float, np.integer, np.floating)
            ) and not isinstance(value, bool):
                params[attr] = float(value)
        self._stages.append(
            FXStage(
                processor=processor,
                is_plugin=True,
                name=name or self._infer_name(processor),
                enabled=enabled,
                mix=mix,
                params=params,
                plugin_config=_capture_plugin_config(processor),
            )
        )
        return self

    def add_plugin(
        self,
        plugin: Any,
        *,
        enabled: bool = True,
        mix: float = 1.0,
        name: str | None = None,
    ) -> FXChain:
        """Deprecated alias for :meth:`add_processor`."""
        warnings.warn(
            "FXChain.add_plugin() is deprecated; use FXChain.add_processor() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.add_processor(plugin, enabled=enabled, mix=mix, name=name)

    def add_stage(
        self,
        fn: Callable[[AudioBuffer], AudioBuffer],
        *,
        enabled: bool = True,
        mix: float = 1.0,
        name: str | None = None,
        params: dict[str, Any] | None = None,
        stream_safe: bool = False,
    ) -> FXChain:
        self._stages.append(
            FXStage(
                processor=fn,
                is_plugin=False,
                name=name or getattr(fn, "__name__", type(fn).__name__),
                enabled=enabled,
                mix=mix,
                params=dict(params or {}),
                stream_safe=stream_safe,
            )
        )
        return self

    def _resolve_stage_index(self, stage: int | str | FXStage) -> int:
        if isinstance(stage, FXStage):
            for i, st in enumerate(self._stages):
                if st is stage:
                    return i
            raise IndexError("FXStage does not belong to this FXChain")
        if isinstance(stage, (int, np.integer)):
            idx = int(stage)
            if idx < 0:
                idx += len(self._stages)
            if not (0 <= idx < len(self._stages)):
                raise IndexError(
                    f"FXChain stage index {stage} out of range (len={len(self._stages)})"
                )
            return idx
        key = str(stage)
        if key.isdigit():
            return self._resolve_stage_index(int(key))
        key = key.removeprefix("fx:")
        key = key.removeprefix("fx.")
        for i, st in enumerate(self._stages):
            if st.name == key or st.method_name == key:
                return i
        raise KeyError(
            f"FXChain has no stage named '{stage}'. Available: "
            + ", ".join(f"{i}:{st.name}" for i, st in enumerate(self._stages))
        )

    def get_stage(self, stage: int | str | FXStage) -> FXStage:
        return self._stages[self._resolve_stage_index(stage)]

    def remove_stage(self, stage: int | str | FXStage) -> FXStage:
        """Remove and return a stage, pruning any parameter modulations bound to it."""
        idx = self._resolve_stage_index(stage)
        removed = self._stages.pop(idx)
        updated_mods: list[dict[str, Any]] = []
        for m in self._param_modulations:
            m_stage = m.get("stage")
            if isinstance(m_stage, FXStage):
                if m_stage is removed:
                    continue
                updated_mods.append(m)
            else:
                mod_idx = int(m_stage)  # type: ignore[arg-type]
                if mod_idx == idx:
                    continue
                if mod_idx > idx:
                    m["stage"] = mod_idx - 1
                updated_mods.append(m)
        self._param_modulations = updated_mods
        return removed

    def replace_stage(
        self,
        stage: int | str | FXStage,
        new_stage: Any,
        *,
        enabled: bool | None = None,
        mix: float | None = None,
        name: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> FXStage:
        """Replace an existing stage in place, pruning modulations bound to the old stage."""
        idx = self._resolve_stage_index(stage)
        old_stage = self._stages[idx]
        replacement, extra_mods = self._coerce_stage(
            new_stage, enabled=enabled, mix=mix, name=name, params=params
        )
        self._stages[idx] = replacement
        self._param_modulations = [
            m
            for m in self._param_modulations
            if m.get("stage") is not old_stage
            and not (isinstance(m.get("stage"), int) and int(m["stage"]) == idx)
        ]
        if extra_mods:
            self._param_modulations.extend(extra_mods)
        return replacement

    def insert_stage(
        self,
        index: int,
        stage: Any,
        *,
        enabled: bool | None = None,
        mix: float | None = None,
        name: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> FXChain:
        """Insert a stage at `index`, preserving modulations on all existing stages."""
        slot, extra_mods = self._coerce_stage(
            stage, enabled=enabled, mix=mix, name=name, params=params
        )
        self._stages.insert(int(index), slot)
        if extra_mods:
            self._param_modulations.extend(extra_mods)
        return self

    def move_stage(self, stage: int | str | FXStage, to_index: int) -> FXChain:
        """Move `stage` to `to_index`, keeping all parameter modulations bound to their stages."""
        from_idx = self._resolve_stage_index(stage)
        if isinstance(to_index, bool) or not isinstance(to_index, (int, np.integer)):
            raise TypeError(
                f"FXChain.move_stage to_index must be an int, got {type(to_index).__name__}"
            )
        dest = int(to_index)
        if dest < 0:
            dest += len(self._stages)
        if not (0 <= dest < len(self._stages)):
            raise IndexError(
                f"FXChain target index {to_index} out of range (len={len(self._stages)})"
            )
        if dest == from_idx:
            return self
        slot = self._stages.pop(from_idx)
        self._stages.insert(dest, slot)
        for entry in self._param_modulations:
            m_stage = entry.get("stage")
            if isinstance(m_stage, FXStage):
                continue
            mod_idx = int(m_stage)  # type: ignore[arg-type]
            if mod_idx == from_idx:
                entry["stage"] = dest
            elif from_idx < dest and from_idx < mod_idx <= dest:
                entry["stage"] = mod_idx - 1
            elif dest < from_idx and dest <= mod_idx < from_idx:
                entry["stage"] = mod_idx + 1
        return self

    def clear_stages(self) -> FXChain:
        """Remove all stages and all attached parameter modulations."""
        self._stages.clear()
        self._param_modulations.clear()
        return self

    def set_stage(
        self,
        stage: int | str | FXStage,
        *,
        enabled: bool | None = None,
        mix: float | None = None,
        params: dict[str, float] | None = None,
    ) -> FXChain:
        slot = self.get_stage(stage)
        if enabled is not None:
            slot.enabled = bool(enabled)
        if mix is not None:
            slot.mix = float(np.clip(float(mix), 0.0, 1.0))
        if params:
            for key, value in params.items():
                slot.set_param(key, value)
        return self

    def set_mix(self, stage: int | str | FXStage, mix: float) -> FXChain:
        self.get_stage(stage).mix = float(np.clip(float(mix), 0.0, 1.0))
        return self

    def reorder_stage(self, stage: int | str | FXStage, new_index: int) -> FXChain:
        warnings.warn(
            "FXChain.reorder_stage() is deprecated; use FXChain.move_stage() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.move_stage(stage, new_index)

    def bypass_stage(
        self, stage: int | str | FXStage, bypassed: bool = True
    ) -> FXChain:
        warnings.warn(
            "FXChain.bypass_stage() is deprecated; use FXChain.set_enabled() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.set_enabled(stage, not bool(bypassed))

    def __getattr__(self, name: str) -> Any:
        target = _DEPRECATED_ALIAS_TARGETS.get(name)
        if target is not None:

            def _alias(*args: Any, **kwargs: Any) -> Any:
                warnings.warn(
                    f"FXChain.{name}() is deprecated; use FXChain.{target}() instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                return getattr(self, target)(*args, **kwargs)

            return _alias
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) - _DEPRECATED_FXCHAIN_ALIASES)


_parallel_descriptor = _DualStageDescriptor(
    "_add_parallel_stage",
    "parallel",
    "Create a new FXChain containing a parallel multi-branch container.",
    "Append a parallel multi-branch container to this FXChain.",
)
FXChain.parallel = _parallel_descriptor  # type: ignore[attr-defined]
FXChain.add_parallel = _parallel_descriptor  # type: ignore[attr-defined]
FXChain.split_parallel = _parallel_descriptor  # type: ignore[attr-defined]
FXChain.frequency_split = _DualStageDescriptor(  # type: ignore[attr-defined]
    "_add_frequency_split_stage",
    "frequency_split",
    "Create a new FXChain containing a multiband frequency-split routing rack.",
    "Append a multiband frequency-split routing rack to this FXChain.",
)
FXChain.mid_side = _DualStageDescriptor(  # type: ignore[attr-defined]
    "_add_mid_side_stage",
    "mid_side",
    "Create a new FXChain containing a Mid/Side stereo routing rack.",
    "Append a Mid/Side stereo routing rack to this FXChain.",
)

_wrap_stage_methods(FXChain)
_register_builtin_stages()

ALLOWED_PRESET_STAGES: frozenset[str] = frozenset(FX_STAGE_REGISTRY)
SUPPORTED_FX_STAGES: frozenset[str] = ALLOWED_PRESET_STAGES

_register_fx_stage_validator(_validate_fx_stage_spec)

__all__ = [
    "ALLOWED_PRESET_STAGES",
    "FX_STAGE_REGISTRY",
    "SUPPORTED_FX_STAGES",
    "_NON_STAGE_METHODS",
    "_OPTIONAL_PARAM_DEFAULTS",
    "_ORIGINAL_METHODS",
    "_PARAM_ALIASES",
    "_PLUGIN_ATTR_MAP",
    "FXChain",
    "FXStage",
    "FXStageDescriptor",
    "ParallelFX",
    "_capture_plugin_config",
    "_rebuild_plugin",
    "_validate_plugin_param",
    "register_fx_stage",
]
