"""Shared stage-chain protocol and mixin for `FXChain` and `MidiFXChain`."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Generic, Protocol, Self, TypeVar, runtime_checkable

import numpy as np


@runtime_checkable
class StageProtocol(Protocol):
    """Minimal structural contract shared by `FXStage` and `MidiFXStage`."""

    name: str
    enabled: bool
    method_name: str | None
    params: dict[str, Any]

    def set_param(self, param: str, value: Any) -> Any: ...

    def inspect(self) -> dict[str, Any]: ...


StageT = TypeVar("StageT", bound=StageProtocol)


@runtime_checkable
class StageChainProtocol(Protocol[StageT]):
    """Shared stage-editing and introspection contract for ordered FX chains."""

    @property
    def stages(self) -> list[StageT]: ...

    @classmethod
    def stage_method_names(cls) -> frozenset[str]: ...

    def __len__(self) -> int: ...

    def __getitem__(self, index: int | slice) -> Any: ...

    def __iter__(self) -> Iterator[StageT]: ...

    def get_stage(self, stage: int | str | StageT) -> StageT: ...

    def insert_stage(self, index: int, stage: Any, **kwargs: Any) -> Any: ...

    def remove_stage(self, stage: int | str | StageT) -> Any: ...

    def replace_stage(
        self, stage: int | str | StageT, new_stage: Any, **kwargs: Any
    ) -> StageT: ...

    def move_stage(self, stage: int | str | StageT, to_index: int) -> Any: ...

    def reorder_stage(self, stage: int | str | StageT, to_index: int) -> Any: ...

    def reorder(self, stage: int | str | StageT, to_index: int) -> Any: ...

    def bypass_stage(self, stage: int | str | StageT, bypassed: bool = True) -> Any: ...

    def bypass(self, stage: int | str | StageT, bypassed: bool = True) -> Any: ...

    def clear_stages(self) -> Any: ...

    def set_enabled(self, stage: int | str | StageT, enabled: bool) -> Any: ...

    def set_stage_param(
        self, stage: int | str | StageT, param: str, value: Any
    ) -> Any: ...

    def set_stage(self, stage: int | str | StageT, **kwargs: Any) -> Any: ...

    def inspect(self) -> list[dict[str, Any]]: ...


class StageChainMixin(Generic[StageT]):
    """Shared stage-CRUD and introspection mixin for `FXChain` and `MidiFXChain`."""

    _stages: list[StageT]

    def _resolve_stage_index(self, stage: int | str | StageT) -> int:
        raise NotImplementedError

    @property
    def stages(self) -> list[StageT]:
        """Public list of stage slots."""
        return self._stages

    def __len__(self) -> int:
        return len(self._stages)

    def __getitem__(self, index: int | slice) -> Any:
        return self._stages[index]

    def __iter__(self) -> Iterator[StageT]:
        return iter(self._stages)

    def get_stage(self, stage: int | str | StageT) -> StageT:
        """Return a stage slot by index, name, method name, or object identity."""
        return self._stages[self._resolve_stage_index(stage)]

    def set_enabled(self, stage: int | str | StageT, enabled: bool) -> Self:
        """Enable or disable a stage slot."""
        self.get_stage(stage).enabled = bool(enabled)
        return self

    def bypass_stage(self, stage: int | str | StageT, bypassed: bool = True) -> Self:
        """Bypass (``bypassed=True``) or re-enable (``bypassed=False``) a stage."""
        self.get_stage(stage).enabled = not bool(bypassed)
        return self

    def bypass(self, stage: int | str | StageT, bypassed: bool = True) -> Self:
        """Backward-compatible alias for :meth:`set_enabled`."""
        return self.set_enabled(stage, not bool(bypassed))

    def set_stage_param(
        self, stage: int | str | StageT, param: str, value: Any
    ) -> Self:
        """Update a single parameter on an existing stage."""
        self.get_stage(stage).set_param(param, value)
        return self

    def move_stage(self, stage: int | str | StageT, to_index: int) -> Self:
        """Move an existing stage to ``to_index``."""
        src_idx = self._resolve_stage_index(stage)
        if isinstance(to_index, bool) or not isinstance(to_index, (int, np.integer)):
            raise TypeError(
                f"{type(self).__name__}.move_stage to_index must be an int, "
                f"got {type(to_index).__name__}"
            )
        dst_idx = int(to_index)
        if dst_idx < 0:
            dst_idx += len(self._stages)
        if not (0 <= dst_idx < len(self._stages)):
            raise IndexError(
                f"{type(self).__name__} target index {to_index} out of range "
                f"(len={len(self._stages)})"
            )
        if dst_idx == src_idx:
            return self
        slot = self._stages.pop(src_idx)
        self._stages.insert(dst_idx, slot)
        return self

    def reorder_stage(self, stage: int | str | StageT, to_index: int) -> Self:
        """Move an existing stage to ``to_index``."""
        return self.move_stage(stage, to_index)

    def reorder(self, stage: int | str | StageT, to_index: int) -> Self:
        """Backward-compatible alias for :meth:`move_stage`."""
        return self.move_stage(stage, to_index)

    def clear_stages(self) -> Self:
        """Remove all stages from the chain."""
        self._stages.clear()
        return self

    def inspect(self) -> list[dict[str, Any]]:
        """Return a structured list of stage metadata dictionaries."""
        return [{"index": i, **st.inspect()} for i, st in enumerate(self._stages)]
