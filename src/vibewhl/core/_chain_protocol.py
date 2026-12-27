"""Shared stage-chain protocol and mixin for `FXChain` and `MidiFXChain`."""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Protocol,
    Self,
    TypeVar,
    runtime_checkable,
)

if TYPE_CHECKING:
    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.core.timeline import NoteEvent, Timeline

import numpy as np

from vibewhl.core.errors import TypeValidationError, VibewhlDeprecationWarning
from vibewhl.core.validation import ValidationIssue


@runtime_checkable
class FreezeSerializable(Protocol):
    """Layer 1 protocol for deterministic freeze-fingerprint payload serialization."""

    def freeze_payload(self) -> Any: ...


@runtime_checkable
class StageProtocol(Protocol):
    """Minimal structural contract shared by `FXStage` and `MidiFXStage`."""

    name: str
    enabled: bool
    method_name: str | None
    params: dict[str, Any]

    def set_param(self, param: str, value: Any) -> Any: ...

    def inspect(self) -> dict[str, Any]: ...

    def validate(self, *, location: str = ...) -> list[ValidationIssue]: ...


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

    def clear_stages(self) -> Any: ...

    def set_enabled(self, stage: int | str | StageT, enabled: bool) -> Any: ...

    def set_stage_param(
        self, stage: int | str | StageT, param: str, value: Any
    ) -> Any: ...

    def set_stage(self, stage: int | str | StageT, **kwargs: Any) -> Any: ...

    def inspect(self) -> list[dict[str, Any]]: ...


class _StageChainMeta(type):
    """Metaclass hiding deprecated stage-chain aliases from ``dir(cls)``."""

    def __dir__(cls) -> list[str]:
        hidden: frozenset[str] = getattr(cls, "_DEPRECATED_ALIASES", frozenset())
        return sorted(set(super().__dir__()) - hidden)


class StageChainMixin(Generic[StageT], metaclass=_StageChainMeta):
    """Shared stage-CRUD, validation, and introspection mixin for `FXChain` and `MidiFXChain`."""

    _stages: list[StageT]
    _stage_type: ClassVar[type[Any]]
    _stage_name_prefixes: ClassVar[tuple[str, ...]] = ()
    _missing_stage_error_cls: ClassVar[type[Exception]] = KeyError
    _validation_location: ClassVar[str] = "chain"
    _validation_issue_code: ClassVar[str] = "invalid_stage"
    _validation_issue_hint: ClassVar[str] = (
        "Add stages via fluent methods or add_stage()."
    )
    _DEPRECATED_ALIAS_TARGETS: ClassVar[dict[str, str]] = {
        "set_stage_enabled": "set_enabled",
        "configure_stage": "set_stage",
    }
    _DEPRECATED_ALIASES: ClassVar[frozenset[str]] = frozenset(
        {
            "reorder_stage",
            "reorder",
            "bypass_stage",
            "bypass",
            "set_stage_enabled",
            "configure_stage",
        }
    )

    def _resolve_stage_index(self, stage: int | str | StageT) -> int:
        cls_name = type(self).__name__
        stage_cls = self._stage_type
        if isinstance(stage, stage_cls):
            for i, st in enumerate(self._stages):
                if st is stage:
                    return i
            raise IndexError(f"{stage_cls.__name__} does not belong to this {cls_name}")
        if isinstance(stage, (int, np.integer)):
            idx = int(stage)
            if idx < 0:
                idx += len(self._stages)
            if not (0 <= idx < len(self._stages)):
                raise IndexError(
                    f"{cls_name} stage index {stage} out of range "
                    f"(len={len(self._stages)})"
                )
            return idx
        key = str(stage)
        if key.isdigit():
            return self._resolve_stage_index(int(key))
        for prefix in self._stage_name_prefixes:
            key = key.removeprefix(prefix)
        for i, st in enumerate(self._stages):
            if st.name == key or st.method_name == key:
                return i
        avail = ", ".join(f"{i}:{st.name}" for i, st in enumerate(self._stages))
        raise self._missing_stage_error_cls(
            f"{cls_name} has no stage named '{stage}'. Available: {avail}"
        )

    def _on_stage_moved(self, from_idx: int, to_idx: int) -> None:
        """Subclass hook invoked after a stage moves from ``from_idx`` to ``to_idx``."""

    def _apply_stage_update(
        self,
        stage: int | str | StageT,
        *,
        enabled: bool | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> StageT:
        """Resolve ``stage`` and apply common ``enabled``/``params`` updates."""
        slot = self.get_stage(stage)
        if enabled is not None:
            slot.enabled = bool(enabled)
        if params:
            for key, value in params.items():
                slot.set_param(key, value)
        return slot

    def validate(self, *, location: str | None = None) -> list[ValidationIssue]:
        """Preflight-validate all stages in this chain without running DSP."""
        loc = self._validation_location if location is None else location
        cls_name = type(self).__name__
        stage_cls = self._stage_type
        issues: list[ValidationIssue] = []
        for idx, stage in enumerate(self._stages):
            if not isinstance(stage, stage_cls):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code=self._validation_issue_code,
                        location=f"{loc}.stages[{idx}]",
                        message=(
                            f"{cls_name} stage[{idx}] must be an {stage_cls.__name__}, "
                            f"got {type(stage).__name__}."
                            if stage_cls.__name__[0] in "AEIOU"
                            else f"{cls_name} stage[{idx}] must be a {stage_cls.__name__}, "
                            f"got {type(stage).__name__}."
                        ),
                        hint=self._validation_issue_hint,
                    )
                )
                continue
            issues.extend(stage.validate(location=f"{loc}.stages[{idx}]({stage.name})"))
        return issues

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
        """Deprecated alias for :meth:`set_enabled`."""
        cls_name = type(self).__name__
        warnings.warn(
            f"{cls_name}.bypass_stage() is deprecated; use {cls_name}.set_enabled() instead.",
            VibewhlDeprecationWarning,
            stacklevel=2,
        )
        return self.set_enabled(stage, not bool(bypassed))

    def bypass(self, stage: int | str | StageT, bypassed: bool = True) -> Self:
        """Deprecated alias for :meth:`set_enabled`."""
        cls_name = type(self).__name__
        warnings.warn(
            f"{cls_name}.bypass() is deprecated; use {cls_name}.set_enabled() instead.",
            VibewhlDeprecationWarning,
            stacklevel=2,
        )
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
            raise TypeValidationError(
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
        self._on_stage_moved(src_idx, dst_idx)
        return self

    def reorder_stage(self, stage: int | str | StageT, to_index: int) -> Self:
        """Deprecated alias for :meth:`move_stage`."""
        cls_name = type(self).__name__
        warnings.warn(
            f"{cls_name}.reorder_stage() is deprecated; use {cls_name}.move_stage() instead.",
            VibewhlDeprecationWarning,
            stacklevel=2,
        )
        return self.move_stage(stage, to_index)

    def reorder(self, stage: int | str | StageT, to_index: int) -> Self:
        """Deprecated alias for :meth:`move_stage`."""
        cls_name = type(self).__name__
        warnings.warn(
            f"{cls_name}.reorder() is deprecated; use {cls_name}.move_stage() instead.",
            VibewhlDeprecationWarning,
            stacklevel=2,
        )
        return self.move_stage(stage, to_index)

    def clear_stages(self) -> Self:
        """Remove all stages from the chain."""
        self._stages.clear()
        return self

    def inspect(self) -> list[dict[str, Any]]:
        """Return a structured list of stage metadata dictionaries."""
        return [{"index": i, **st.inspect()} for i, st in enumerate(self._stages)]

    def freeze_payload(self) -> dict[str, Any]:
        """Return deterministic JSON-serializable state for track freeze hashing."""
        return {
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "stages": [
                {
                    "name": str(getattr(st, "name", type(st).__name__)),
                    "method_name": getattr(st, "method_name", None),
                    "enabled": bool(getattr(st, "enabled", True)),
                    "params": dict(getattr(st, "params", {})),
                }
                for st in self._stages
            ],
        }

    def __getattr__(self, name: str) -> Any:
        target = self._DEPRECATED_ALIAS_TARGETS.get(name)
        if target is not None:
            cls_name = type(self).__name__

            def _alias(*args: Any, **kwargs: Any) -> Any:
                warnings.warn(
                    f"{cls_name}.{name}() is deprecated; use {cls_name}.{target}() instead.",
                    VibewhlDeprecationWarning,
                    stacklevel=2,
                )
                return getattr(self, target)(*args, **kwargs)

            return _alias
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) - self._DEPRECATED_ALIASES)


@runtime_checkable
class AudioChainProtocol(Protocol):
    """Structural protocol satisfied by ``FXChain``, ``AudioEffectRack``, and custom audio chains."""

    def process(self, buf: AudioBuffer, *args: Any, **kwargs: Any) -> AudioBuffer:
        """Process stereo audio and return an ``AudioBuffer``."""
        ...


@runtime_checkable
class MidiProcessorProtocol(Protocol):
    """Structural protocol satisfied by ``MidiFXChain``, ``MidiFXRack``, and MIDI processors."""

    def process(
        self,
        notes: Sequence[NoteEvent],
        timeline: Timeline | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> list[NoteEvent]:
        """Transform a sequence of MIDI ``NoteEvent`` items."""
        ...


@runtime_checkable
class MidiChainProtocol(MidiProcessorProtocol, Protocol):
    """Structural protocol for MIDI chains supporting cloning and validation."""

    def clone(self) -> Any:
        """Return a deep copy of the MIDI processor."""
        ...
