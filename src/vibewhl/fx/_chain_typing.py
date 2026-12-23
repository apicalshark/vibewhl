"""Typing-only host declaration for FXChain mixin classes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vibewhl.fx._stage import FXStage


class _FXChainMixinHost:
    """Typed attribute and helper declarations shared across FXChain mixins."""

    _stages: list[FXStage]
    _param_modulations: Any
    _resolve_stage_index: Any
    add_processor: Any
    add_stage: Any
    get_stage: Any
