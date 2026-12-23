"""Composite fluent stage builder mixin for FXChain."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from vibewhl.core.buffer import AudioBuffer
from vibewhl.fx import racks as _racks
from vibewhl.fx._builders_core import _CoreBuildersMixin
from vibewhl.fx._builders_creative import _CreativeBuildersMixin
from vibewhl.fx._builders_studio import _StudioBuildersMixin
from vibewhl.fx._stage import FXStage, ParallelFX

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain


class _FXChainBuildersMixin(_CoreBuildersMixin, _CreativeBuildersMixin, _StudioBuildersMixin):
    """Fluent built-in FX stage builders and multi-branch routing helpers."""

    def _add_parallel_stage(
        self,
        chains: Sequence[FXChain | Callable[[AudioBuffer], AudioBuffer] | None] | None,
        weights: Sequence[float] | None = None,
        *,
        enabled: bool = True,
        mix: float = 1.0,
    ) -> FXChain:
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

    def _parallel(
        self,
        chains: Sequence[FXChain | Callable[[AudioBuffer], AudioBuffer] | None] | None = None,
        weights: Sequence[float] | None = None,
        *,
        enabled: bool = True,
        mix: float = 1.0,
    ) -> FXChain:
        return self._add_parallel_stage(chains, weights, enabled=enabled, mix=mix)

    def _add_frequency_split_stage(
        self,
        crossovers: Sequence[float],
        chains: Sequence[FXChain | Callable[[AudioBuffer], AudioBuffer] | None] | None = None,
        *,
        weights: Sequence[float] | None = None,
        mutes: Sequence[bool] | None = None,
        solos: Sequence[bool] | None = None,
        linear_phase: bool = False,
        width_oct: float = 0.22,
        enabled: bool = True,
        mix: float = 1.0,
        stage_mix: float | None = None,
    ) -> FXChain:
        container = _racks.FrequencySplitFX(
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
        mid_chain: FXChain | Callable[[AudioBuffer], AudioBuffer] | None = None,
        side_chain: FXChain | Callable[[AudioBuffer], AudioBuffer] | None = None,
        *,
        mid_gain_db: float = 0.0,
        side_gain_db: float = 0.0,
        enabled: bool = True,
        mix: float = 1.0,
        stage_mix: float | None = None,
    ) -> FXChain:
        container = _racks.MidSideFX(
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
