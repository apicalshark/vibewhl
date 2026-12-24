"""Shared ``from_preset`` helpers for file-backed and sample-backed instruments."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from vibewhl.core.errors import ParameterValidationError
from vibewhl.instruments._preset_validation import (
    _FALLBACK_PATH_KEYS,
    _validate_preset_paths,
    _validate_preset_source,
)

if TYPE_CHECKING:
    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.core.presets import Preset

_InstrumentT = TypeVar("_InstrumentT")

__all__ = [
    "build_sample_backed_instrument_from_preset",
    "resolve_file_backed_preset_source",
]


def resolve_file_backed_preset_source(
    preset: Preset,
    *,
    expected_kind: str | None = None,
    cls_name: str | None = None,
    fallback_keys: Sequence[str] = _FALLBACK_PATH_KEYS,
    missing_message: str,
    allow_external_paths: bool = False,
    allowed_root: str | Path | None = None,
) -> tuple[str, bool]:
    """Validate a file-backed instrument ``Preset`` and resolve its validated source.

    Returns ``(validated_source, is_bundled)``.
    """
    if expected_kind is not None and preset.kind != expected_kind:
        owner = cls_name or expected_kind
        raise ParameterValidationError(
            f"{owner}.from_preset() requires kind='{expected_kind}', got '{preset.kind}'."
        )

    _validate_preset_paths(
        preset,
        allow_external_paths=allow_external_paths,
        allowed_root=allowed_root,
    )
    source = preset.instrument
    source_field = "instrument"
    if not source:
        for key in fallback_keys:
            if preset.params.get(key):
                source = str(preset.params[key])
                source_field = f"params.{key}"
                break
    if not source:
        raise ParameterValidationError(missing_message)

    return _validate_preset_source(
        source,
        kind=preset.kind,
        preset_name=preset.name,
        field_name=source_field,
        allow_external_paths=allow_external_paths,
        allowed_root=allowed_root,
    )


def build_sample_backed_instrument_from_preset(
    cls: type[_InstrumentT],
    preset: Preset,
    *,
    resolve_audio_source: Callable[..., AudioBuffer],
    expected_kind: str | None = None,
    fallback_keys: Sequence[str] = _FALLBACK_PATH_KEYS,
    missing_message: str,
    normalize_params: Callable[[dict[str, Any]], None] | None = None,
    allow_external_paths: bool = False,
    allowed_root: str | Path | None = None,
) -> _InstrumentT:
    """Validate and instantiate a sample-backed instrument class from a ``Preset``."""
    validated_source, is_bundled = resolve_file_backed_preset_source(
        preset,
        expected_kind=expected_kind,
        cls_name=cls.__name__,
        fallback_keys=fallback_keys,
        missing_message=missing_message,
        allow_external_paths=allow_external_paths,
        allowed_root=allowed_root,
    )
    excluded = set(fallback_keys)
    inst_params = {k: v for k, v in preset.params.items() if k not in excluded}
    if normalize_params is not None:
        normalize_params(inst_params)
    if is_bundled:
        buf = resolve_audio_source(validated_source, allow_filesystem=False)
        inst: Any = cls(buf, **inst_params)  # type: ignore[call-arg]
        inst.source = validated_source
        return inst
    return cls(validated_source, **inst_params)  # type: ignore[call-arg]
