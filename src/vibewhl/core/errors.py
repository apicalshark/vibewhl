"""Typed exception hierarchy and shared numeric parameter validation helpers.

Re-exports the bottom-layer stdlib-only exceptions from ``vibewhl.theory._errors``
alongside ``SessionValidationError`` and ``MissingDependencyError`` so every layer
in the 5-layer DAG can raise and catch structured domain exceptions without
introducing import cycles or pulling in heavy DSP dependencies.
"""

from __future__ import annotations

from typing import Any

from vibewhl.theory._errors import (
    AssetNotFoundError,
    CorruptAudioError,
    DSPExecutionError,
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
    VibewhlDeprecationWarning,
    VibewhlError,
    _json_safe_value,
    validate_finite_float,
    validate_optional_finite_float,
)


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

    def __init__(
        self,
        message: str,
        *,
        report: Any | None = None,
        issues: list[Any] | None = None,
        code: str | None = "missing_dependency",
        hint: str | None = None,
        location: str | None = None,
    ) -> None:
        super().__init__(
            message,
            report=report,
            issues=issues,
            code=code,
            hint=hint,
            location=location,
        )


class MacroRouteDisabledError(VibewhlError, KeyError):
    """Raised when a MacroKnob has an explicitly disabled route matching a target."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = "macro_route_disabled",
        hint: str | None = None,
        location: str | None = None,
    ) -> None:
        super().__init__(message, code=code, hint=hint, location=location)


class OfflineAssetError(VibewhlError, RuntimeError):
    """Raised when an asset is missing from local cache while offline mode is enabled."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = "offline_asset_missing",
        hint: str | None = None,
        location: str | None = None,
    ) -> None:
        super().__init__(message, code=code, hint=hint, location=location)


__all__ = [
    "AssetNotFoundError",
    "CorruptAudioError",
    "DSPExecutionError",
    "LookupValidationError",
    "MacroRouteDisabledError",
    "MissingDependencyError",
    "OfflineAssetError",
    "ParameterValidationError",
    "SessionValidationError",
    "TypeValidationError",
    "VibewhlDeprecationWarning",
    "VibewhlError",
    "_json_safe_value",
    "validate_finite_float",
    "validate_optional_finite_float",
]
