"""Leaf hook registry for lazy FXChain/rack preset serialization without import cycles."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_FX_PRESET_SERIALIZER: Callable[[Any, str], Any] | None = None
_FX_PRESET_DESERIALIZER: Callable[[Any], Any] | None = None
_FX_RACK_WRAPPER: Callable[[Any], Any] | None = None


def register_fx_preset_handlers(
    serializer: Callable[[Any, str], Any],
    deserializer: Callable[[Any], Any],
    rack_wrapper: Callable[[Any], Any] | None = None,
) -> None:
    """Register lazy FXChain preset serialization and rack-wrapping handlers."""
    global _FX_PRESET_SERIALIZER, _FX_PRESET_DESERIALIZER, _FX_RACK_WRAPPER
    _FX_PRESET_SERIALIZER = serializer
    _FX_PRESET_DESERIALIZER = deserializer
    if rack_wrapper is not None:
        _FX_RACK_WRAPPER = rack_wrapper


def _wrap_effect_rack_in_chain(rack: Any) -> Any:
    if _FX_RACK_WRAPPER is None:
        raise RuntimeError(
            "FX rack wrapper is not registered; import vibewhl.fx first."
        )
    return _FX_RACK_WRAPPER(rack)


def _serialize_fx_branch_to_preset_dict(
    branch: Any, *, label: str
) -> dict[str, Any] | None:
    if branch is None:
        return None
    if hasattr(branch, "_stages") and _FX_PRESET_SERIALIZER is not None:
        return dict(_FX_PRESET_SERIALIZER(branch, label).model_dump(mode="json"))
    to_preset = getattr(branch, "to_preset", None)
    if callable(to_preset):
        return dict(to_preset(name=label).model_dump(mode="json"))
    raise ValueError(
        f"Cannot serialize {label} of type {type(branch).__name__} to Preset; "
        "use an FXChain or serializable rack."
    )


def _deserialize_fx_branch_from_preset_dict(data: Any) -> Any:
    if data is None:
        return None
    if _FX_PRESET_DESERIALIZER is None:
        raise RuntimeError(
            "FX preset deserializer is not registered; import vibewhl.fx first."
        )
    return _FX_PRESET_DESERIALIZER(data)
