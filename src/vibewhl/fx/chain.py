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
from vibewhl.fx._studio_registry import (
    build_studio_fx_processor,
    check_non_processor_analyzer,
    extract_studio_fx_params,
    resolve_studio_fx_stage_name,
)

_DEPRECATED_FXCHAIN_ALIAS_TARGETS: dict[str, str] = {
    **StageChainMixin._DEPRECATED_ALIAS_TARGETS,
    "set_stage_mix": "set_mix",
    "modulate": "modulate_param",
    "add_param_modulation": "modulate_param",
    "automate_param": "modulate_param",
    "channel_utility": "track_utility",
    "add_plugin": "add_processor",
}
_DEPRECATED_FXCHAIN_ALIASES: frozenset[str] = (
    StageChainMixin._DEPRECATED_ALIASES | frozenset(_DEPRECATED_FXCHAIN_ALIAS_TARGETS)
)


class FXChain(
    _FXChainBuildersMixin,
    _FXChainProcessingMixin,
    _FXChainStageOpsMixin,
    StageChainMixin[FXStage],
):
    """Fluent, ordered studio FX chain operating on canonical AudioBuffers."""

    _stage_type = FXStage
    _stage_name_prefixes = ("fx:", "fx.")
    _validation_location = "fx"
    _validation_issue_code = "invalid_fx_stage"
    _validation_issue_hint = (
        "Add stages via FXChain fluent methods, add_processor(), or add_stage()."
    )
    _DEPRECATED_ALIAS_TARGETS = _DEPRECATED_FXCHAIN_ALIAS_TARGETS
    _DEPRECATED_ALIASES = _DEPRECATED_FXCHAIN_ALIASES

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

    def freeze_payload(self) -> dict[str, Any]:
        """Return deterministic JSON-serializable state for track freeze hashing."""
        stages_payload: list[dict[str, Any]] = []
        for st in self._stages:
            entry: dict[str, Any] = {
                "name": str(st.name),
                "method_name": st.method_name,
                "enabled": bool(st.enabled),
                "mix": float(st.mix),
                "params": dict(st.params),
            }
            proc = st.processor
            if proc is not None and (
                st.method_name is None
                or hasattr(proc, "freeze_payload")
                or hasattr(proc, "chains")
                or hasattr(proc, "bands")
                or hasattr(proc, "mid_chain")
            ):
                entry["processor"] = proc
            stages_payload.append(entry)
        return {
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "stages": stages_payload,
            "param_modulations": list(self._param_modulations),
        }

    @classmethod
    def stage_method_names(cls) -> frozenset[str]:
        """Return the read-only allowlist of callable fluent FX stage method names."""
        return frozenset(
            name
            for name in ALLOWED_PRESET_STAGES
            if FX_STAGE_REGISTRY[name].dispatch_mode == "method"
        )

    @classmethod
    def registered_stage_names(cls) -> frozenset[str]:
        """Return the read-only allowlist of all registered FX stage names (fluent + studio)."""
        return ALLOWED_PRESET_STAGES

    def apply_stage(
        self,
        stage_name: str,
        /,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        name: str | None = None,
        **params: Any,
    ) -> FXChain:
        """Apply any registered FX stage (fluent or studio FX) through one uniform dispatcher."""
        from vibewhl.core.errors import LookupValidationError

        desc = FX_STAGE_REGISTRY.get(stage_name)
        if desc is None:
            raise LookupValidationError(f"Unknown FXChain stage {stage_name!r}.")
        if desc.dispatch_mode == "studio_fx":
            return self.studio_fx(
                stage_name, enabled=enabled, stage_mix=stage_mix, name=name, **params
            )
        kw: dict[str, Any] = {
            **params,
            **({"enabled": enabled} if not enabled else {}),
            **({"stage_mix": stage_mix} if stage_mix is not None else {}),
            **({"name": name} if name is not None else {}),
        }
        return getattr(self, stage_name)(**kw)

    def uses_dawdreamer(self, _seen: set[int] | None = None) -> bool:
        """Return True if any stage in this chain may invoke DawDreamer/Faust or an opaque callable."""
        from vibewhl.core.faust_util import object_uses_dawdreamer

        seen = set() if _seen is None else _seen
        seen.add(id(self))
        for st in self._stages:
            proc = getattr(st, "processor", None)
            if proc is not None and callable(getattr(proc, "uses_dawdreamer", None)):
                if id(proc) in seen:
                    continue
                if proc.uses_dawdreamer(seen):
                    return True
                continue
            if getattr(st, "is_plugin", False):
                continue
            if getattr(st, "requires_main_thread", False):
                return True
            mname = getattr(st, "method_name", None)
            if mname is not None:
                desc = FX_STAGE_REGISTRY.get(mname)
                if desc is not None:
                    if desc.requires_main_thread:
                        if (
                            mname == "de_esser"
                            and st.params.get("sidechain") is not None
                        ):
                            continue
                        return True
                    if (
                        proc is not None
                        and not callable(proc)
                        and object_uses_dawdreamer(proc, seen)
                    ):
                        return True
                    continue
            if proc is not None and object_uses_dawdreamer(proc, seen):
                return True
        return False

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

    def studio_fx(
        self,
        fx: str | type[Any] | Any,
        /,
        *,
        enabled: bool = True,
        stage_mix: float | None = None,
        name: str | None = None,
        **params: Any,
    ) -> FXChain:
        """Attach a registered PR #203 studio FX processor by stage name, class, or instance."""
        from vibewhl.core.errors import ParameterValidationError

        check_non_processor_analyzer(fx)
        stage_name = resolve_studio_fx_stage_name(fx)
        if stage_name is None:
            if isinstance(fx, str):
                raise ParameterValidationError(
                    f"Unknown studio FX stage {fx!r}. Use a registered studio FX class name "
                    "from FX_STAGE_REGISTRY (e.g. 'AquatonReverb', 'ChoraleFX', 'KornkreisFX')."
                )
            raise ParameterValidationError(
                f"Expected a registered studio FX name, class, or instance; got {type(fx).__name__}."
            )
        desc = FX_STAGE_REGISTRY[stage_name]
        effective_stage_mix = stage_mix
        call_params = dict(params)
        if (
            "mix" in call_params
            and not desc.has_internal_mix
            and effective_stage_mix is None
        ):
            effective_stage_mix = call_params.pop("mix")
        if isinstance(fx, (str, type)):
            processor, _ = build_studio_fx_processor(stage_name, call_params)
        elif call_params:
            merged = extract_studio_fx_params(fx)
            merged.update(call_params)
            processor, _ = build_studio_fx_processor(stage_name, merged)
        else:
            processor = fx
        slot_mix = (
            1.0
            if effective_stage_mix is None
            else float(np.clip(float(effective_stage_mix), 0.0, 1.0))
        )
        extracted_params = extract_studio_fx_params(processor)
        explicit_keys: set[str] = set(call_params.keys())
        if not isinstance(fx, (str, type)):
            stage_desc = FX_STAGE_REGISTRY.get(stage_name)
            if stage_desc is not None:
                for k, v in extracted_params.items():
                    if k in stage_desc.defaults and stage_desc.defaults[k] != v:
                        explicit_keys.add(k)
        self._stages.append(
            FXStage(
                processor=processor,
                is_plugin=False,
                name=name or stage_name,
                enabled=enabled,
                mix=slot_mix,
                method_name=stage_name,
                params=extracted_params,
                explicit_params=explicit_keys,
            )
        )
        return self

    def add_processor(
        self,
        processor: Any,
        *,
        enabled: bool = True,
        mix: float = 1.0,
        name: str | None = None,
    ) -> FXChain:
        """Append an external ``pedalboard`` DSP processor or registered studio FX to this FX Chain."""
        check_non_processor_analyzer(processor)
        studio_stage = resolve_studio_fx_stage_name(processor)
        if studio_stage is not None and not isinstance(processor, (str, type)):
            extracted = extract_studio_fx_params(processor)
            desc = FX_STAGE_REGISTRY.get(studio_stage)
            explicit_keys = (
                {
                    k
                    for k, v in extracted.items()
                    if k in desc.defaults and desc.defaults[k] != v
                }
                if desc is not None
                else set()
            )
            self._stages.append(
                FXStage(
                    processor=processor,
                    is_plugin=False,
                    name=name or studio_stage,
                    enabled=enabled,
                    mix=mix,
                    method_name=studio_stage,
                    params=extracted,
                    explicit_params=explicit_keys,
                )
            )
            return self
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

    @property
    def latency_samples(self) -> int:
        """Total reported processing latency in samples (>= 0) across enabled stages."""
        return sum(st.latency_samples for st in self._stages if st.enabled)

    def add_stage(
        self,
        fn: Callable[[AudioBuffer], AudioBuffer],
        *,
        enabled: bool = True,
        mix: float = 1.0,
        name: str | None = None,
        params: dict[str, Any] | None = None,
        stream_safe: bool = False,
        latency_samples: int | None = None,
    ) -> FXChain:
        check_non_processor_analyzer(fn)
        if latency_samples is not None and (
            isinstance(latency_samples, bool) or int(latency_samples) < 0
        ):
            from vibewhl.core.errors import ParameterValidationError

            raise ParameterValidationError(
                f"latency_samples must be a non-negative integer, got {latency_samples!r}"
            )
        studio_stage = resolve_studio_fx_stage_name(fn)
        if studio_stage is not None and not isinstance(fn, (str, type)):
            stage_params = extract_studio_fx_params(fn)
            explicit_keys = set(params.keys()) if params else set()
            if params:
                stage_params.update(params)
            desc = FX_STAGE_REGISTRY.get(studio_stage)
            if desc is not None:
                for k, v in stage_params.items():
                    if k in desc.defaults and desc.defaults[k] != v:
                        explicit_keys.add(k)
            self._stages.append(
                FXStage(
                    processor=fn,
                    is_plugin=False,
                    name=name or studio_stage,
                    enabled=enabled,
                    mix=mix,
                    method_name=studio_stage,
                    params=stage_params,
                    stream_safe=stream_safe,
                    _latency_samples=None
                    if latency_samples is None
                    else int(latency_samples),
                    explicit_params=explicit_keys,
                )
            )
            return self
        self._stages.append(
            FXStage(
                processor=fn,
                is_plugin=False,
                name=name or getattr(fn, "__name__", type(fn).__name__),
                enabled=enabled,
                mix=mix,
                params=dict(params or {}),
                stream_safe=stream_safe,
                _latency_samples=None
                if latency_samples is None
                else int(latency_samples),
            )
        )
        return self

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

    def _on_stage_moved(self, from_idx: int, to_idx: int) -> None:
        """Remap integer-indexed parameter modulations after moving a stage."""
        for entry in self._param_modulations:
            m_stage = entry.get("stage")
            if isinstance(m_stage, FXStage):
                continue
            mod_idx = int(m_stage)  # type: ignore[arg-type]
            if mod_idx == from_idx:
                entry["stage"] = to_idx
            elif from_idx < to_idx and from_idx < mod_idx <= to_idx:
                entry["stage"] = mod_idx - 1
            elif to_idx < from_idx and to_idx <= mod_idx < from_idx:
                entry["stage"] = mod_idx + 1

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
        params: dict[str, Any] | None = None,
    ) -> FXChain:
        slot = self._apply_stage_update(stage, enabled=enabled, params=params)
        if mix is not None:
            slot.mix = float(np.clip(float(mix), 0.0, 1.0))
        return self

    def set_mix(self, stage: int | str | FXStage, mix: float) -> FXChain:
        self.get_stage(stage).mix = float(np.clip(float(mix), 0.0, 1.0))
        return self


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

ALLOWED_PRESET_STAGES: frozenset[str] = frozenset(
    name for name, desc in FX_STAGE_REGISTRY.items() if not desc.deprecated
)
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
