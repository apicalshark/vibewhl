"""Bottom-layer stdlib-only typed exception hierarchy for vibewhl.

Lives in ``vibewhl.theory._errors`` (bottom of the ADR 0010 5-layer DAG) so
every layer — including ``vibewhl.theory`` — can raise and catch structured
domain exceptions without upward imports or heavy DSP dependencies.

Public callers should import these exceptions from ``vibewhl.core.errors`` or
top-level ``vibewhl``.
"""

from __future__ import annotations

import math
from typing import Any


def _json_safe_value(value: Any) -> Any:
    """Return a JSON-serializable representation of an arbitrary parameter value."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    return repr(value)


class VibewhlDeprecationWarning(DeprecationWarning):
    """Deprecation warning emitted by vibewhl APIs, shims, and legacy parameters.

    Subclasses :class:`DeprecationWarning` so existing ``DeprecationWarning``
    filters and ``pytest.warns(DeprecationWarning)`` assertions continue to match,
    while allowing callers and test suites to target vibewhl deprecations cleanly
    without coupling to third-party library warnings.
    """


class VibewhlError(Exception):
    """Base structured domain exception for all vibewhl errors.

    Carries optional machine-readable ``code``, actionable ``hint``, and
    ``location`` metadata alongside ``to_dict()`` serialization.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        hint: str | None = None,
        location: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message: str = str(message)
        self.code: str | None = code
        self.hint: str | None = hint
        self.location: str | None = location

    def __str__(self) -> str:
        return self.message

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary describing this error."""
        return {
            "type": type(self).__name__,
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
            "location": self.location,
        }


class ParameterValidationError(VibewhlError, ValueError):
    """Raised when a numeric or domain parameter is non-finite or out of range.

    Subclasses both :class:`VibewhlError` and :class:`ValueError` so existing
    ``except ValueError`` handlers remain fully backward compatible.
    """

    def __init__(
        self,
        message: str,
        *,
        parameter: str | None = None,
        value: Any = None,
        valid_range: str | None = None,
        code: str | None = "invalid_parameter",
        hint: str | None = None,
        location: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            hint=hint,
            location=location or parameter,
        )
        self.parameter: str | None = parameter
        self.value: Any = value
        self.valid_range: str | None = valid_range

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary including parameter metadata."""
        data = super().to_dict()
        data["parameter"] = self.parameter
        data["value"] = _json_safe_value(self.value)
        data["valid_range"] = self.valid_range
        return data


class LookupValidationError(VibewhlError, KeyError):
    """Raised when a named preset, track, bus, target, or registry key is missing.

    Subclasses both :class:`VibewhlError` and :class:`KeyError` so existing
    ``except KeyError`` handlers remain fully backward compatible.
    """

    def __init__(
        self,
        message: str,
        *,
        key: Any = None,
        valid_values: list[str] | tuple[str, ...] | None = None,
        code: str | None = "invalid_lookup",
        hint: str | None = None,
        location: str | None = None,
    ) -> None:
        VibewhlError.__init__(
            self,
            message,
            code=code,
            hint=hint,
            location=location,
        )
        self.key: Any = key
        self.valid_values: list[str] | None = (
            [str(v) for v in valid_values] if valid_values is not None else None
        )

    def __str__(self) -> str:
        return self.message

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary including lookup metadata."""
        data = super().to_dict()
        data["key"] = _json_safe_value(self.key)
        if self.valid_values is not None:
            data["valid_values"] = list(self.valid_values)
        return data


class TypeValidationError(VibewhlError, TypeError):
    """Raised when a parameter or container entry has an unsupported Python type.

    Subclasses both :class:`VibewhlError` and :class:`TypeError` so existing
    ``except TypeError`` handlers remain fully backward compatible.
    """

    def __init__(
        self,
        message: str,
        *,
        parameter: str | None = None,
        expected_type: str | None = None,
        actual_type: str | None = None,
        code: str | None = "invalid_type",
        hint: str | None = None,
        location: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            hint=hint,
            location=location or parameter,
        )
        self.parameter: str | None = parameter
        self.expected_type: str | None = expected_type
        self.actual_type: str | None = actual_type

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary including type metadata."""
        data = super().to_dict()
        data["parameter"] = self.parameter
        data["expected_type"] = self.expected_type
        data["actual_type"] = self.actual_type
        return data


class AssetNotFoundError(VibewhlError, FileNotFoundError):
    """Raised when a required audio file, soundbank, IR, or preset file is missing.

    Subclasses both :class:`VibewhlError` and :class:`FileNotFoundError` so
    existing ``except FileNotFoundError`` / ``except OSError`` handlers remain
    fully backward compatible.
    """

    def __init__(
        self,
        message: str,
        *,
        path: Any = None,
        code: str | None = "asset_not_found",
        hint: str | None = None,
        location: str | None = None,
    ) -> None:
        VibewhlError.__init__(
            self,
            message,
            code=code,
            hint=hint,
            location=location,
        )
        self.path: str | None = str(path) if path is not None else None
        if self.path is not None:
            self.filename = self.path

    def __str__(self) -> str:
        return self.message

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary including asset path metadata."""
        data = super().to_dict()
        data["path"] = self.path
        return data


class CorruptAudioError(VibewhlError, ValueError):
    """Raised when an audio or MIDI file is unreadable, truncated, or corrupt.

    Subclasses both :class:`VibewhlError` and :class:`ValueError` so existing
    ``except ValueError`` handlers remain backward compatible.
    """

    def __init__(
        self,
        message: str,
        *,
        path: str | None = None,
        code: str | None = "corrupt_audio",
        hint: str | None = None,
        location: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            hint=hint,
            location=location or (str(path) if path is not None else None),
        )
        self.path: str | None = str(path) if path is not None else None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary including path metadata."""
        data = super().to_dict()
        data["path"] = self.path
        return data


class DSPExecutionError(VibewhlError, RuntimeError):
    """Raised when DSP rendering, compilation, or runtime audio processing fails.

    Subclasses both :class:`VibewhlError` and :class:`RuntimeError` so existing
    ``except RuntimeError`` handlers remain fully backward compatible.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str | None = "dsp_execution_error",
        hint: str | None = None,
        location: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            hint=hint,
            location=location,
        )


def _format_range(
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> str:
    if strictly_positive and max_value is not None:
        return f"(0, {max_value}]"
    if strictly_positive:
        return "> 0"
    if min_value is not None and max_value is not None:
        return f"[{min_value}, {max_value}]"
    if min_value is not None:
        return f">= {min_value}"
    if max_value is not None:
        return f"<= {max_value}"
    return "finite"


def validate_finite_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
    location: str | None = None,
    hint: str | None = None,
) -> float:
    """Validate that ``value`` is a finite float within optional bounds.

    Rejects ``bool``, non-numeric values, ``NaN``, ``+/-Inf``, and out-of-range
    values by raising :class:`ParameterValidationError`.
    """
    valid_range = _format_range(
        min_value=min_value,
        max_value=max_value,
        strictly_positive=strictly_positive,
    )
    if isinstance(value, bool):
        raise TypeValidationError(
            f"{name} must be a finite number ({valid_range}), got {value!r}",
            parameter=name,
            expected_type="float",
            actual_type=type(value).__name__,
            hint=hint or f"Pass a finite float in {valid_range} for {name}.",
            location=location or name,
        )
    try:
        val = float(value)
    except TypeError as exc:
        raise TypeValidationError(
            f"{name} must be a finite number ({valid_range}), got {value!r}",
            parameter=name,
            expected_type="float",
            actual_type=type(value).__name__,
            hint=hint or f"Pass a finite float in {valid_range} for {name}.",
            location=location or name,
        ) from exc
    except ValueError as exc:
        raise ParameterValidationError(
            f"{name} must be a finite number ({valid_range}), got {value!r}",
            parameter=name,
            value=value,
            valid_range=valid_range,
            hint=hint or f"Pass a finite float in {valid_range} for {name}.",
            location=location or name,
        ) from exc
    if not math.isfinite(val):
        raise ParameterValidationError(
            f"{name} must be finite, got {value!r}",
            parameter=name,
            value=value,
            valid_range=valid_range,
            hint=hint or f"Pass a finite float in {valid_range} for {name}.",
            location=location or name,
        )
    if strictly_positive and val <= 0.0:
        raise ParameterValidationError(
            f"{name} must be > 0, got {value!r}",
            parameter=name,
            value=value,
            valid_range=valid_range,
            hint=hint or f"Pass a finite float > 0 for {name}.",
            location=location or name,
        )
    if min_value is not None and val < min_value:
        raise ParameterValidationError(
            f"{name} must be >= {min_value}, got {value!r}",
            parameter=name,
            value=value,
            valid_range=valid_range,
            hint=hint or f"Pass a value in {valid_range} for {name}.",
            location=location or name,
        )
    if max_value is not None and val > max_value:
        raise ParameterValidationError(
            f"{name} must be <= {max_value}, got {value!r}",
            parameter=name,
            value=value,
            valid_range=valid_range,
            hint=hint or f"Pass a value in {valid_range} for {name}.",
            location=location or name,
        )
    return val


def validate_optional_finite_float(
    name: str,
    value: Any | None,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
    location: str | None = None,
    hint: str | None = None,
) -> float | None:
    """Validate an optional finite float parameter, passing ``None`` through."""
    if value is None:
        return None
    return validate_finite_float(
        name,
        value,
        min_value=min_value,
        max_value=max_value,
        strictly_positive=strictly_positive,
        location=location,
        hint=hint,
    )


__all__ = [
    "AssetNotFoundError",
    "CorruptAudioError",
    "DSPExecutionError",
    "LookupValidationError",
    "ParameterValidationError",
    "TypeValidationError",
    "VibewhlDeprecationWarning",
    "VibewhlError",
    "_json_safe_value",
    "validate_finite_float",
    "validate_optional_finite_float",
]
