"""Shared preflight validation issue and report models.

Kept dependency-free (only Pydantic + stdlib) so core, FX, MIDI FX, rack, and
instrument modules can implement zero-DSP ``validate()`` methods without
circular imports with ``vibewhl.core.session``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field

from vibewhl.core.errors import MissingDependencyError, SessionValidationError


class ValidationIssue(BaseModel):
    """A single preflight validation error, warning, or informational finding."""

    severity: Literal["error", "warning", "info"] = "error"
    code: str
    location: str
    message: str
    hint: str = ""


class ValidationReport(BaseModel):
    """Structured preflight validation report returned by ``Session.validate()``."""

    issues: list[ValidationIssue] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ok(self) -> bool:
        """True when zero error-severity issues were found."""
        return not any(issue.severity == "error" for issue in self.issues)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    def add_error(self, code: str, location: str, message: str, hint: str = "") -> None:
        self.issues.append(
            ValidationIssue(
                severity="error",
                code=code,
                location=location,
                message=message,
                hint=hint,
            )
        )

    def add_warning(
        self, code: str, location: str, message: str, hint: str = ""
    ) -> None:
        self.issues.append(
            ValidationIssue(
                severity="warning",
                code=code,
                location=location,
                message=message,
                hint=hint,
            )
        )

    def extend(self, issues: Sequence[ValidationIssue] | ValidationReport) -> None:
        """Append structured issues emitted by component ``validate()`` methods."""
        if isinstance(issues, ValidationReport):
            self.issues.extend(issues.issues)
        else:
            self.issues.extend(issues)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    def summary(self) -> str:
        if self.ok:
            if not self.issues:
                return "Session validation passed (0 issues)."
            header = f"Session validation passed with {len(self.warnings)} warning(s):"
        else:
            header = (
                f"Session validation failed with {len(self.errors)} error(s)"
                + (f" and {len(self.warnings)} warning(s)" if self.warnings else "")
                + ":"
            )
        lines = [header]
        for issue in self.issues:
            line = (
                f"  [{issue.severity.upper()}] ({issue.code}) "
                f"{issue.location}: {issue.message}"
            )
            if issue.hint:
                line += f" | Hint: {issue.hint}"
            lines.append(line)
        return "\n".join(lines)

    def raise_for_errors(self) -> None:
        errs = self.errors
        if not errs:
            return
        if all(e.code == "missing_ffmpeg" for e in errs):
            raise MissingDependencyError(
                self.summary(),
                report=self,
                issues=self.issues,
                code="missing_ffmpeg",
                hint=errs[0].hint or None,
                location=errs[0].location or None,
            )
        raise SessionValidationError(
            self.summary(),
            report=self,
            issues=self.issues,
            code=errs[0].code if len(errs) == 1 else "session_validation_failed",
            hint=errs[0].hint or None,
            location=errs[0].location or None,
        )
