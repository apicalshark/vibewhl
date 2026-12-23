"""Chainable studio FX wrapping Pedalboard and DawDreamer Faust DSP."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pedalboard import Reverb

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx._builders import _FXChainBuildersMixin
from vibewhl.fx._descriptors import (
    _NON_STAGE_METHODS,
    _ORIGINAL_METHODS,
    FX_STAGE_REGISTRY,
    FXStageDescriptor,
    _build_method_processor,
    _FrequencySplitDescriptor,
    _MidSideDescriptor,
    _ParallelDescriptor,
    _register_builtin_stages,
    _wrap_stage_methods,
    register_fx_stage,
)
from vibewhl.fx._modulation import (
    _compile_param_curves as _compile_param_curves_impl,
)
from vibewhl.fx._modulation import (
    _process_stage_modulated as _process_stage_modulated_impl,
)
from vibewhl.fx._modulation import (
    modulate_param as _modulate_param_impl,
)
from vibewhl.fx._modulation import (
    remove_modulation as _remove_modulation_impl,
)
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx._stage import (
    _OPTIONAL_PARAM_DEFAULTS,
    _PARAM_ALIASES,
    _PLUGIN_ATTR_MAP,
    FXStage,
    ParallelFX,
    _capture_plugin_config,
    _rebuild_plugin,
    _validate_plugin_param,
)
from vibewhl.fx._stage import _coerce_stage as _coerce_stage_impl
from vibewhl.fx._stage import _infer_name as _infer_name_impl

if TYPE_CHECKING:
    from vibewhl.core.timeline import Timeline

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


class FXChain(_FXChainBuildersMixin):
    """Fluent, ordered studio FX chain operating on canonical AudioBuffers."""

    def __init__(self) -> None:
        # ``_stages`` contains FXStage wrappers around plugins/callables.
        self._stages: list[FXStage] = []
        self._param_modulations: list[dict[str, Any]] = []

    @property
    def stages(self) -> list[FXStage]:
        """Public list of stage slots (mutable ``enabled``/``mix``/params)."""
        return self._stages

    @classmethod
    def stage_method_names(cls) -> frozenset[str]:
        """Return the read-only allowlist of public FX stage method names."""
        return ALLOWED_PRESET_STAGES

    def __len__(self) -> int:
        return len(self._stages)

    def __getitem__(self, index: int | slice) -> Any:
        return self._stages[index]

    def add_plugin(
        self,
        plugin: Any,
        *,
        enabled: bool = True,
        mix: float = 1.0,
        name: str | None = None,
    ) -> FXChain:
        params: dict[str, Any] = {}
        for attr in dir(plugin):
            if attr.startswith("_") or attr in ("is_effect", "is_instrument"):
                continue
            try:
                value = getattr(plugin, attr)
            except Exception:  # noqa: BLE001 - properties may raise on probe
                value = None
            if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
                params[attr] = float(value)
        self._stages.append(
            FXStage(
                processor=plugin,
                is_plugin=True,
                name=name or _infer_name_impl(self, plugin),
                enabled=enabled,
                mix=mix,
                params=params,
                plugin_config=_capture_plugin_config(plugin),
            )
        )
        return self

    def add_stage(
        self,
        fn: Callable[[AudioBuffer], AudioBuffer],
        *,
        enabled: bool = True,
        mix: float = 1.0,
        name: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> FXChain:
        self._stages.append(
            FXStage(
                processor=fn,
                is_plugin=False,
                name=name or getattr(fn, "__name__", type(fn).__name__),
                enabled=enabled,
                mix=mix,
                params=dict(params or {}),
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
                raise IndexError(f"FXChain stage index {stage} out of range (len={len(self._stages)})")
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
        replacement, extra_mods = _coerce_stage_impl(self, 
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
        slot, extra_mods = _coerce_stage_impl(self, 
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

    # Fluent/imperative per-slot controls (multiple intuitive spellings).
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

    def set_enabled(self, stage: int | str | FXStage, enabled: bool) -> FXChain:
        self.get_stage(stage).enabled = bool(enabled)
        return self

    def set_mix(self, stage: int | str | FXStage, mix: float) -> FXChain:
        self.get_stage(stage).mix = float(np.clip(float(mix), 0.0, 1.0))
        return self

    def set_stage_param(self, stage: int | str | FXStage, param: str, value: float) -> FXChain:
        self.get_stage(stage).set_param(param, value)
        return self

    def remove_modulation(
        self,
        stage: int | str | FXStage | None = None,
        param: str | None = None,
    ) -> list[dict[str, Any]]:
        """Remove parameter modulations matching `stage` (and optional `param`); returns removed entries."""
        return _remove_modulation_impl(self, stage=stage, param=param)

    def modulate_param(
        self,
        stage: int | str | FXStage,
        param: str,
        source: Any,
        *,
        depth: float = 1.0,
        base: float | None = None,
        mode: Literal["add", "replace", "multiply"] = "add",
        timeline: Timeline | None = None,
        trigger: AudioBuffer | None = None,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> FXChain:
        """Attach an inline parameter source (LFO/Modulator/AutomationLane) to a stage."""
        return _modulate_param_impl(
            self,
            stage,
            param,
            source,
            depth=depth,
            base=base,
            mode=mode,
            timeline=timeline,
            trigger=trigger,
            min_value=min_value,
            max_value=max_value,
        )

    def _process_stage_modulated(
        self,
        slot: FXStage,
        buf: AudioBuffer,
        curves: dict[str, np.ndarray],
        *,
        sidechain_trigger: AudioBuffer | None = None,
    ) -> AudioBuffer:
        return _process_stage_modulated_impl(
            self,
            slot,
            buf,
            curves,
            sidechain_trigger=sidechain_trigger,
        )

    def _compile_param_curves(
        self,
        param_curves: Mapping[int, Mapping[str, np.ndarray]] | None,
        timeline: Timeline | None,
        num_samples: int,
    ) -> dict[int, dict[str, np.ndarray]]:
        return _compile_param_curves_impl(self, param_curves, timeline, num_samples)

    def __getattr__(self, name: str) -> Any:
        if name == "reorder_stage":
            def _reorder_stage(stage: int | str | FXStage, new_index: int) -> FXChain:
                warnings.warn(
                    "FXChain.reorder_stage() is deprecated; use FXChain.move_stage() instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                return self.move_stage(stage, new_index)

            return _reorder_stage
        if name == "bypass_stage":
            def _bypass_stage(stage: int | str | FXStage, bypassed: bool = True) -> FXChain:
                warnings.warn(
                    "FXChain.bypass_stage() is deprecated; use FXChain.set_enabled() instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                return self.set_enabled(stage, not bool(bypassed))

            return _bypass_stage
        canonical = _DEPRECATED_ALIAS_TARGETS.get(name)
        if canonical is not None:
            target_method = getattr(self, canonical)

            def _deprecated_alias(*args: Any, **kwargs: Any) -> FXChain:
                warnings.warn(
                    f"FXChain.{name}() is deprecated; use FXChain.{canonical}() instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                return target_method(*args, **kwargs)

            return _deprecated_alias
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) - _DEPRECATED_FXCHAIN_ALIASES)

    @staticmethod
    def _apply_stage_mix(stage: FXStage, dry: AudioBuffer, wet: AudioBuffer) -> AudioBuffer:
        if stage.mix >= 1.0:
            return wet
        m = float(np.clip(stage.mix, 0.0, 1.0))
        length = max(dry.num_samples, wet.num_samples)
        dry_aligned = dry.pad_or_trim(length)
        wet_aligned = wet.pad_or_trim(length)
        out = dry_aligned.data.astype(np.float32) * (1.0 - m) + wet_aligned.data.astype(np.float32) * m
        return AudioBuffer(out.astype(np.float32))

    def _process_stage(
        self,
        stage: FXStage,
        current: AudioBuffer,
        *,
        sidechain_trigger: AudioBuffer | None = None,
    ) -> AudioBuffer:
        if not stage.enabled or stage.mix <= 0.0 or current.num_samples == 0:
            return current
        desc = FX_STAGE_REGISTRY.get(stage.method_name or stage.name)
        if (
            sidechain_trigger is not None
            and desc is not None
            and desc.supports_sidechain_context
            and desc.sidechain_param is not None
            and stage.params.get(desc.sidechain_param) is None
        ):
            bound_params = dict(stage.params)
            bound_params[desc.sidechain_param] = sidechain_trigger
            processor, is_plugin = desc.build_processor(bound_params)
            temp = FXStage(
                processor=processor,
                is_plugin=is_plugin,
                name=stage.name,
                enabled=True,
                mix=1.0,
                method_name=stage.method_name,
                params=bound_params,
            )
            wet = temp.process_wet(current)
            return self._apply_stage_mix(stage, current, wet)
        return stage.process(current)


    def process(
        self,
        buf: AudioBuffer,
        *,
        param_curves: dict[Any, dict[str, Any]] | None = None,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
    ) -> AudioBuffer:
        """Process ``buf`` through all active stages in order.

        ``mix=0.0`` or ``enabled=False`` stages are skipped bit-identically.
        Optional ``param_curves`` maps stage index/name -> parameter -> array for
        block overlap-add parameter modulation.
        """
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self._stages:
            return AudioBuffer(buf.data.copy())

        compiled = self._compile_param_curves(param_curves, timeline, buf.num_samples)
        current = AudioBuffer(buf.data.copy())
        pb_batch: list[Any] = []

        def _flush_pb() -> None:
            nonlocal current, pb_batch
            if pb_batch:
                out = run_pedalboard(pb_batch, current.data, SAMPLE_RATE)
                current = AudioBuffer(out).pad_or_trim(current.num_samples)
                pb_batch = []

        for idx, stage in enumerate(self._stages):
            stage_curves = compiled.get(idx)
            has_enabled_mod = bool(
                stage_curves and any(stage.param_name(k) == "enabled" for k in stage_curves)
            )
            has_mix_mod = bool(
                stage_curves
                and any(stage._is_stage_mix_param(stage.param_name(k)) for k in stage_curves)
            )
            if not stage.enabled and not has_enabled_mod:
                continue
            if stage_curves:
                if stage.mix <= 0.0 and not has_mix_mod:
                    continue
                _flush_pb()
                current = self._process_stage_modulated(
                    stage, current, stage_curves, sidechain_trigger=sidechain_trigger
                )
                continue
            if stage.mix <= 0.0:
                continue
            if (
                stage.is_plugin
                and isinstance(stage.processor, Reverb)
                and stage.params.get("mix") is not None
                and float(stage.params["mix"]) <= 0.0
            ):
                continue
            if stage.is_plugin and stage.mix >= 1.0:
                pb_batch.append(stage.processor)
            else:
                _flush_pb()
                current = self._process_stage(stage, current, sidechain_trigger=sidechain_trigger)

        _flush_pb()
        return current

    def __call__(
        self,
        buf: AudioBuffer,
        *,
        param_curves: dict[Any, dict[str, Any]] | None = None,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
    ) -> AudioBuffer:
        return self.process(
            buf,
            param_curves=param_curves,
            timeline=timeline,
            sidechain_trigger=sidechain_trigger,
        )



_parallel_descriptor = _ParallelDescriptor()
FXChain.parallel = _parallel_descriptor  # type: ignore[assignment]
FXChain.add_parallel = _parallel_descriptor  # type: ignore[attr-defined]
FXChain.split_parallel = _parallel_descriptor  # type: ignore[attr-defined]
FXChain.frequency_split = _FrequencySplitDescriptor()  # type: ignore[attr-defined]
FXChain.mid_side = _MidSideDescriptor()  # type: ignore[attr-defined]

_wrap_stage_methods(FXChain)
_register_builtin_stages()

# Read-only allowlist of public fluent FX stage method names safe for preset dispatch.
ALLOWED_PRESET_STAGES: frozenset[str] = frozenset(FX_STAGE_REGISTRY)
SUPPORTED_FX_STAGES: frozenset[str] = ALLOWED_PRESET_STAGES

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
    "_build_method_processor",
    "_capture_plugin_config",
    "_rebuild_plugin",
    "_validate_plugin_param",
    "register_fx_stage",
]
