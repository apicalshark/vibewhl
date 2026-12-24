"""Typed exception hierarchy and shared numeric parameter validation helpers.

Layer 1 (``vibewhl.core``) stdlib-only module so every layer in the 5-layer DAG
can raise and catch structured domain exceptions without introducing import
cycles or pulling in heavy DSP dependencies.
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

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary describing this error."""
        return {
            "type": type(self).__name__,
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
            "location": self.location,
        }


class SessionValidationError(VibewhlError, ValueError):
    """Raised when ``Session.validate()`` / ``ValidationReport.raise_for_errors()`` fails.

    Subclasses both :class:`VibewhlError` and :class:`ValueError` so existing
    ``except ValueError`` handlers remain fully backward compatible.
    """

    def __init__(
        self,
        message: str,
        *,
        report: Any | None = None,
        issues: list[Any] | None = None,
        code: str | None = None,
        hint: str | None = None,
        location: str | None = None,
    ) -> None:
        resolved_issues = (
            list(issues)
            if issues is not None
            else (
                list(report.issues)
                if report is not None and hasattr(report, "issues")
                else []
            )
        )
        error_issues = [
            issue
            for issue in resolved_issues
            if getattr(issue, "severity", None) == "error"
        ]
        if code is None:
            if len(error_issues) == 1 and getattr(error_issues[0], "code", None):
                code = str(error_issues[0].code)
            else:
                code = "session_validation_failed"
        if hint is None and error_issues:
            first_hint = getattr(error_issues[0], "hint", "")
            hint = str(first_hint) if first_hint else None
        if location is None and error_issues:
            first_loc = getattr(error_issues[0], "location", "")
            location = str(first_loc) if first_loc else None

        super().__init__(message, code=code, hint=hint, location=location)
        self.report: Any | None = report
        self.issues: list[Any] = resolved_issues

    @property
    def errors(self) -> list[Any]:
        """Return only error-severity issues attached to this validation failure."""
        return [
            issue
            for issue in self.issues
            if getattr(issue, "severity", None) == "error"
        ]

    @staticmethod
    def _serialize_issue(issue: Any) -> dict[str, Any]:
        if hasattr(issue, "model_dump") and callable(issue.model_dump):
            return dict(issue.model_dump())
        if isinstance(issue, dict):
            return dict(issue)
        return {
            "severity": getattr(issue, "severity", "error"),
            "code": getattr(issue, "code", ""),
            "location": getattr(issue, "location", ""),
            "message": getattr(issue, "message", str(issue)),
            "hint": getattr(issue, "hint", ""),
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary including structured validation issues."""
        data = super().to_dict()
        data["issues"] = [self._serialize_issue(issue) for issue in self.issues]
        data["errors"] = [self._serialize_issue(issue) for issue in self.errors]
        return data


class MissingDependencyError(SessionValidationError, RuntimeError):
    """Raised when an optional external runtime dependency (e.g. ffmpeg) is missing.

    Subclasses both :class:`SessionValidationError` and :class:`RuntimeError` so
    existing ``except RuntimeError`` and ``except ValueError`` handlers remain
    fully backward compatible.
    """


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
        raise ParameterValidationError(
            f"{name} must be a finite number ({valid_range}), got {value!r}",
            parameter=name,
            value=value,
            valid_range=valid_range,
            hint=hint or f"Pass a finite float in {valid_range} for {name}.",
            location=location or name,
        )
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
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
    "MissingDependencyError",
    "ParameterValidationError",
    "SessionValidationError",
    "VibewhlError",
    "validate_finite_float",
    "validate_optional_finite_float",
]
