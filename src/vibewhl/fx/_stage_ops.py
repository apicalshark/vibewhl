"""Stage coercion, modulation registration, and rack-stage helpers for FXChain."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.params import Param
from vibewhl.fx import modular as _modular
from vibewhl.fx._stage import FXStage
from vibewhl.fx._stage_meta import ParallelFX

if TYPE_CHECKING:
    from vibewhl.core.timeline import Timeline


if TYPE_CHECKING:
    from vibewhl.fx._chain_typing import _FXChainMixinHost
else:
    _FXChainMixinHost = object


class _FXChainStageOpsMixin(_FXChainMixinHost):
    """Mixin providing stage coercion, modulation, and rack-stage helpers."""

    def _coerce_stage(
        self,
        stage: Any,
        *,
        enabled: bool | None = None,
        mix: float | None = None,
        name: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> tuple[FXStage, list[dict[str, Any]]]:
        """Coerce an FXStage, single-stage FXChain, Pedalboard plugin, or callable into an FXStage."""

        def _apply_params(slot: FXStage, updates: dict[str, Any]) -> None:
            if slot.method_name is not None or slot.is_plugin:
                for k, v in updates.items():
                    slot.set_param(k, v)
            else:
                slot.params.update(updates)

        extra_mods: list[dict[str, Any]] = []
        if isinstance(stage, FXStage):
            slot = stage
            if enabled is not None:
                slot.enabled = bool(enabled)
            if mix is not None:
                slot.mix = float(np.clip(float(mix), 0.0, 1.0))
            if name is not None:
                slot.name = str(name)
            if params:
                _apply_params(slot, params)
            return slot, extra_mods
        if isinstance(stage, type(self)):
            if len(stage._stages) != 1:
                raise ValueError(
                    f"Expected a single-stage FXChain, got {len(stage._stages)} stages"
                )
            slot = stage._stages[0]
            if enabled is not None:
                slot.enabled = bool(enabled)
            if mix is not None:
                slot.mix = float(np.clip(float(mix), 0.0, 1.0))
            if name is not None:
                slot.name = str(name)
            if params:
                _apply_params(slot, params)
            for m in stage._param_modulations:
                m_stage = m.get("stage")
                if m_stage is slot or (isinstance(m_stage, int) and m_stage == 0):
                    copied = dict(m)
                    copied["stage"] = slot
                    extra_mods.append(copied)
            return slot, extra_mods
        if hasattr(stage, "is_effect") or hasattr(stage, "is_instrument"):
            tmp = type(self)()
            tmp.add_processor(
                stage,
                enabled=True if enabled is None else bool(enabled),
                mix=1.0 if mix is None else float(np.clip(float(mix), 0.0, 1.0)),
                name=name,
            )
            slot = tmp._stages[0]
            if params:
                _apply_params(slot, params)
            return slot, extra_mods
        if callable(stage):
            tmp = type(self)()
            tmp.add_stage(
                stage,
                enabled=True if enabled is None else bool(enabled),
                mix=1.0 if mix is None else float(np.clip(float(mix), 0.0, 1.0)),
                name=name,
                params=params,
            )
            return tmp._stages[0], extra_mods
        raise TypeError(
            f"Expected FXStage, single-stage FXChain, Pedalboard plugin, or callable; got {type(stage).__name__}"
        )

    def remove_modulation(
        self,
        stage: int | str | FXStage | None = None,
        param: str | None = None,
    ) -> list[dict[str, Any]]:
        """Remove parameter modulations matching `stage` (and optional `param`); returns removed entries."""
        target_stage = self.get_stage(stage) if stage is not None else None
        removed: list[dict[str, Any]] = []
        kept: list[dict[str, Any]] = []
        for entry in self._param_modulations:
            entry_stage = entry.get("stage")
            if isinstance(entry_stage, int) and 0 <= entry_stage < len(self._stages):
                entry_stage = self._stages[entry_stage]
            if target_stage is not None and entry_stage is not target_stage:
                kept.append(entry)
                continue
            if param is not None:
                canon = (
                    entry_stage.param_name(str(param))
                    if isinstance(entry_stage, FXStage)
                    else str(param)
                )
                if entry.get("param") != canon and entry.get("param") != str(param):
                    kept.append(entry)
                    continue
            removed.append(entry)
        self._param_modulations = kept
        return removed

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
    ) -> Self:
        """Attach an inline parameter source (LFO/Modulator/AutomationLane) to a stage."""
        idx = self._resolve_stage_index(stage)
        if mode not in ("add", "replace", "multiply"):
            raise ValueError(
                f"Unknown parameter modulation mode '{mode}'. Valid: add, replace, multiply"
            )
        slot = self._stages[idx]
        canon = slot.param_name(str(param))
        try:
            slot.get_param(canon)
        except (KeyError, TypeError, ValueError) as exc:
            avail = ", ".join(slot.params) or "(none)"
            raise KeyError(
                f"FX stage {idx}:{slot.name} has no numeric parameter '{param}'. Available: {avail}"
            ) from exc
        self._param_modulations.append(
            {
                "stage": slot,
                "param": canon,
                "source": source,
                "depth": float(depth),
                "base": None if base is None else float(base),
                "mode": mode,
                "timeline": timeline,
                "trigger": trigger,
                "min_value": min_value,
                "max_value": max_value,
            }
        )
        return self

    def _add_parallel_stage(
        self,
        chains: Sequence[Any] | None = None,
        weights: Sequence[float] | None = None,
        *,
        enabled: bool = True,
        mix: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Dry/wet mix for parallel container",
            ),
        ] = 1.0,
    ) -> Self:
        if chains is None:
            raise ValueError("FXChain.parallel() requires chains=[...]")
        container = ParallelFX(chains, weights, enabled=True, mix=1.0)
        self._stages.append(
            FXStage(
                processor=container,
                is_plugin=False,
                name="parallel",
                enabled=enabled,
                mix=mix,
                method_name="parallel",
                params={"chains": list(chains), "weights": container.weights},
            )
        )
        return self

    def _add_frequency_split_stage(
        self,
        crossovers: Annotated[
            Sequence[float],
            Param(
                min=20.0,
                max=20000.0,
                unit="Hz",
                description="Ascending crossover split frequencies in Hz",
            ),
        ],
        chains: Sequence[Any] | None = None,
        *,
        weights: Sequence[float] | None = None,
        mutes: Sequence[bool] | None = None,
        solos: Sequence[bool] | None = None,
        linear_phase: bool = False,
        width_oct: Annotated[
            float,
            Param(
                min=0.0,
                unit="octaves",
                description="Linear-phase transition width in octaves",
            ),
        ] = 0.22,
        enabled: bool = True,
        mix: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet blend")
        ] = 1.0,
        stage_mix: Annotated[
            float | None,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Optional stage-level wet/dry override",
            ),
        ] = None,
    ) -> Self:
        container = _modular.FrequencySplitFX(
            crossovers,
            chains,
            weights=weights,
            mutes=mutes,
            solos=solos,
            linear_phase=linear_phase,
            width_oct=width_oct,
            enabled=True,
            mix=1.0,
        )
        effective_mix = float(mix) if stage_mix is None else float(stage_mix)
        self._stages.append(
            FXStage(
                processor=container,
                is_plugin=False,
                name="frequency_split",
                enabled=enabled,
                mix=effective_mix,
                method_name="frequency_split",
                params={
                    "crossovers": list(container.crossovers),
                    "chains": list(container.chains),
                    "weights": list(container.weights),
                    "mutes": list(container.mutes),
                    "solos": list(container.solos),
                    "linear_phase": container.linear_phase,
                    "width_oct": container.width_oct,
                },
            )
        )
        return self

    def _add_mid_side_stage(
        self,
        mid_chain: Any = None,
        side_chain: Any = None,
        *,
        mid_gain_db: Annotated[
            float, Param(unit="dB", description="Mid-channel output gain in dB")
        ] = 0.0,
        side_gain_db: Annotated[
            float, Param(unit="dB", description="Side-channel output gain in dB")
        ] = 0.0,
        enabled: bool = True,
        mix: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet blend")
        ] = 1.0,
        stage_mix: Annotated[
            float | None,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Optional stage-level wet/dry override",
            ),
        ] = None,
    ) -> Self:
        container = _modular.MidSideFX(
            mid_chain,
            side_chain,
            mid_gain_db=mid_gain_db,
            side_gain_db=side_gain_db,
            enabled=True,
            mix=1.0,
        )
        effective_mix = float(mix) if stage_mix is None else float(stage_mix)
        self._stages.append(
            FXStage(
                processor=container,
                is_plugin=False,
                name="mid_side",
                enabled=enabled,
                mix=effective_mix,
                method_name="mid_side",
                params={
                    "mid_chain": container.mid_chain,
                    "side_chain": container.side_chain,
                    "mid_gain_db": container.mid_gain_db,
                    "side_gain_db": container.side_gain_db,
                },
            )
        )
        return self


def build_context_stage(
    stage: FXStage,
    *,
    timeline: Timeline | None,
    sidechain_trigger: AudioBuffer | None,
) -> tuple[FXStage, AudioBuffer | None]:
    """Return ``(effective_stage, process_kwarg_sidechain)`` with tempo/sidechain bound."""
    from vibewhl.fx._descriptors import FX_STAGE_REGISTRY

    desc = FX_STAGE_REGISTRY.get(stage.method_name or stage.name)
    if desc is None:
        return stage, None

    bound_params: dict[str, Any] | None = None
    process_sc: AudioBuffer | None = None

    # 1. Timeline BPM binding (unless explicitly overridden by caller)
    if (
        timeline is not None
        and desc.supports_tempo_context
        and desc.tempo_param is not None
        and desc.tempo_param not in getattr(stage, "explicit_params", ())
    ):
        t_param = desc.tempo_param
        cur_bpm = stage.params.get(t_param)
        default_bpm = desc.defaults.get(t_param)
        if (
            cur_bpm is None
            or default_bpm is None
            or abs(float(cur_bpm) - float(default_bpm)) <= 1e-6
        ):
            target_bpm = float(timeline.bpm)
            bpm_bounds = desc.param_ranges.get(t_param)
            if bpm_bounds is not None:
                lo, hi = bpm_bounds
                if lo is not None and target_bpm < float(lo):
                    target_bpm = float(lo)
                if hi is not None and target_bpm > float(hi):
                    target_bpm = float(hi)
            if cur_bpm is None or abs(float(cur_bpm) - target_bpm) > 1e-6:
                bound_params = dict(stage.params)
                bound_params[t_param] = target_bpm

    # 2. Sidechain trigger binding (init_param vs process_kwarg)
    if (
        sidechain_trigger is not None
        and desc.supports_sidechain_context
        and desc.sidechain_param is not None
    ):
        if desc.sidechain_delivery == "process_kwarg":
            process_sc = sidechain_trigger
            if (
                desc.name == "Pump3FX"
                and "source" not in stage.explicit_params
                and stage.params.get("source") != "audio"
            ):
                if bound_params is None:
                    bound_params = dict(stage.params)
                bound_params["source"] = "audio"
        elif stage.params.get(desc.sidechain_param) is None:
            if bound_params is None:
                bound_params = dict(stage.params)
            bound_params[desc.sidechain_param] = sidechain_trigger

    if bound_params is None:
        return stage, process_sc

    processor, is_plugin = desc.build_processor(bound_params)
    temp = FXStage(
        processor=processor,
        is_plugin=is_plugin,
        name=stage.name,
        enabled=True,
        mix=1.0,
        method_name=stage.method_name,
        params=bound_params,
        explicit_params=set(stage.explicit_params),
    )
    return temp, process_sc


def build_studio_fx_stage(
    processor: Any,
    stage_name: str,
    *,
    name: str | None = None,
    enabled: bool = True,
    mix: float = 1.0,
    call_params: dict[str, Any] | None = None,
    extra_params: dict[str, Any] | None = None,
    from_instance: bool = True,
    stream_safe: bool = False,
    latency_samples: int | None = None,
) -> FXStage:
    """Construct an ``FXStage`` for a registered studio FX instance."""
    from vibewhl.fx._studio_registry import (
        extract_studio_fx_params,
        infer_studio_fx_explicit_params,
    )

    extracted = extract_studio_fx_params(processor)
    if extra_params:
        extracted.update(extra_params)
    explicit_keys = infer_studio_fx_explicit_params(
        stage_name,
        extracted,
        call_params=call_params if call_params is not None else extra_params,
        from_instance=from_instance,
    )
    return FXStage(
        processor=processor,
        is_plugin=False,
        name=name or stage_name,
        enabled=enabled,
        mix=mix,
        method_name=stage_name,
        params=extracted,
        stream_safe=stream_safe,
        _latency_samples=None if latency_samples is None else int(latency_samples),
        explicit_params=explicit_keys,
    )
