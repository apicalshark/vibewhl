"""Lambda-stage preflight parameter validation extracted from fx/_stage.py."""

from __future__ import annotations

from typing import Any

from vibewhl.core.validation import ValidationIssue
from vibewhl.fx import modular as _modular
from vibewhl.fx.validation import (
    MAX_OVERSAMPLE,
    MIN_OVERSAMPLE,
    validate_db,
    validate_finite,
    validate_hz,
    validate_int_range,
    validate_positive,
)


def validate_lambda_stage_params(
    method: str | None,
    p: dict[str, Any],
    location: str,
) -> list[ValidationIssue]:
    """Validate built-in lambda-wrapped stages whose builders defer domain checks."""
    issues: list[ValidationIssue] = []

    if method == "haas_delay":
        try:
            _modular._validate_haas_delay_params(
                delay_ms=p.get("delay_ms", 12.0),
                channel=p.get("channel", "right"),
                mix=p.get("mix", 1.0),
            )
        except (ValueError, TypeError) as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_fx_stage_param",
                    location=location,
                    message=str(exc),
                    hint="Use delay_ms in [0.1, 40.0], channel in {'left', 'right'}, and mix in [0.0, 1.0].",
                )
            )
    elif method == "multiband_imager":
        try:
            _modular._validate_multiband_imager_params(
                crossovers=p.get("crossovers", (140.0, 3500.0)),
                widths=p.get("widths", (0.0, 1.0, 1.25)),
            )
        except (ValueError, TypeError) as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_fx_stage_param",
                    location=location,
                    message=str(exc),
                    hint="Provide strictly ascending crossovers in (20.0, 20000.0) Hz and len(crossovers)+1 finite widths.",
                )
            )
    elif method in ("channel_utility", "track_utility"):
        try:
            validate_finite("gain_db", p.get("gain_db", 0.0))
        except (ValueError, TypeError) as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_fx_stage_param",
                    location=f"{location}.gain_db",
                    message=str(exc),
                    hint="Set gain_db to a finite float.",
                )
            )
    elif method == "mid_side_eq":
        for hp_key in ("mid_hp_hz", "side_hp_hz"):
            val = p.get(hp_key)
            if val is not None:
                try:
                    validate_hz(hp_key, val, allow_zero=True)
                except (ValueError, TypeError) as exc:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="invalid_fx_stage_param",
                            location=f"{location}.{hp_key}",
                            message=str(exc),
                            hint=f"Set {hp_key} to None or a valid frequency in Hz.",
                        )
                    )
        for hz_key in (
            "mid_low_hz",
            "mid_peak_hz",
            "mid_high_hz",
            "side_low_hz",
            "side_peak_hz",
            "side_high_hz",
        ):
            if hz_key in p:
                try:
                    validate_hz(hz_key, p[hz_key])
                except (ValueError, TypeError) as exc:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="invalid_fx_stage_param",
                            location=f"{location}.{hz_key}",
                            message=str(exc),
                            hint=f"Set {hz_key} to a valid frequency in Hz.",
                        )
                    )
        for db_key in (
            "mid_low_db",
            "mid_peak_db",
            "mid_high_db",
            "side_low_db",
            "side_peak_db",
            "side_high_db",
        ):
            if db_key in p:
                try:
                    validate_db(db_key, p[db_key])
                except (ValueError, TypeError) as exc:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="invalid_fx_stage_param",
                            location=f"{location}.{db_key}",
                            message=str(exc),
                            hint=f"Set {db_key} to a finite dB value.",
                        )
                    )
        for q_key in ("mid_peak_q", "side_peak_q"):
            if q_key in p:
                try:
                    validate_positive(q_key, p[q_key])
                except (ValueError, TypeError) as exc:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="invalid_fx_stage_param",
                            location=f"{location}.{q_key}",
                            message=str(exc),
                            hint=f"Set {q_key} to a positive finite Q factor.",
                        )
                    )
    elif method == "tape_warmth":
        try:
            validate_finite("warmth", p.get("warmth", 0.0))
        except (ValueError, TypeError) as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_fx_stage_param",
                    location=f"{location}.warmth",
                    message=str(exc),
                    hint="Set warmth to a finite float in [0.0, 1.0].",
                )
            )
        try:
            validate_int_range(
                "oversample",
                p.get("oversample", 4),
                min_value=MIN_OVERSAMPLE,
                max_value=MAX_OVERSAMPLE,
            )
        except (ValueError, TypeError) as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_fx_stage_param",
                    location=f"{location}.oversample",
                    message=str(exc),
                    hint=f"Set oversample to an integer in [{MIN_OVERSAMPLE}, {MAX_OVERSAMPLE}].",
                )
            )
    elif method == "ultrasonic_lowpass":
        try:
            validate_hz("cutoff_hz", p.get("cutoff_hz", 18500.0))
        except (ValueError, TypeError) as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_fx_stage_param",
                    location=f"{location}.cutoff_hz",
                    message=str(exc),
                    hint="Set cutoff_hz to a valid frequency in Hz.",
                )
            )
        try:
            validate_int_range("order", p.get("order", 4), min_value=1, max_value=12)
        except (ValueError, TypeError) as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_fx_stage_param",
                    location=f"{location}.order",
                    message=str(exc),
                    hint="Set order to a positive integer.",
                )
            )
    elif method == "soft_clipper":
        for key in ("ceiling_db", "drive_db"):
            if key in p:
                try:
                    validate_finite(key, p[key])
                except (ValueError, TypeError) as exc:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="invalid_fx_stage_param",
                            location=f"{location}.{key}",
                            message=str(exc),
                            hint=f"Set {key} to a finite float in dB.",
                        )
                    )
        if "oversample" in p:
            try:
                validate_int_range(
                    "oversample",
                    p["oversample"],
                    min_value=MIN_OVERSAMPLE,
                    max_value=MAX_OVERSAMPLE,
                )
            except (ValueError, TypeError) as exc:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_fx_stage_param",
                        location=f"{location}.oversample",
                        message=str(exc),
                        hint=f"Set oversample to an integer in [{MIN_OVERSAMPLE}, {MAX_OVERSAMPLE}].",
                    )
                )
    return issues
