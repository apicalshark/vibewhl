"""Validation helper functions extracted from session validation and mix-helpers modules."""

from __future__ import annotations

from typing import Any

from vibewhl.core.analysis import _validate_curve_options
from vibewhl.core.buffer import (
    _validate_wav_export_options,
    validate_pan_law,
    validate_pan_mode,
)
from vibewhl.core.dither import normalize_dither_mode
from vibewhl.core.errors import (
    ParameterValidationError,
    validate_finite_float,
    validate_optional_finite_float,
)
from vibewhl.core.routing_types import _normalize_sends


def validate_take_lanes(
    playlist: Any,
    report: Any,
    *,
    track_names: Any = None,
) -> None:
    """Validate any TakeLanes registered on the Session playlist."""
    take_lanes = getattr(playlist, "take_lanes", None)
    if not isinstance(take_lanes, dict):
        return
    known_tracks = set(track_names) if track_names is not None else None
    for track_name, lane in take_lanes.items():
        if known_tracks is not None and track_name not in known_tracks:
            report.add_warning(
                code="orphan_take_lane",
                location=f"playlist.take_lanes[{track_name!r}]",
                message=(
                    f"TakeLane '{track_name}' does not match any Track in Session.tracks."
                ),
                hint=(
                    f"Add a track named '{track_name}' or remove the orphan take lane "
                    "from Session.playlist.take_lanes."
                ),
            )
        val_fn = getattr(lane, "validate", None)
        if callable(val_fn):
            report.extend(val_fn(location=f"playlist.take_lanes[{track_name!r}]"))


def validate_session_mix_params_helper(session: Any, report: Any) -> None:
    """Defensively validate finiteness & bounds of Session/Track/Bus/VCA/Send/Sidechain mix params."""

    def _chk(
        location: str,
        name: str,
        value: Any,
        *,
        min_value: float | None = None,
        max_value: float | None = None,
        strictly_positive: bool = False,
        optional: bool = False,
    ) -> None:
        try:
            fn = validate_optional_finite_float if optional else validate_finite_float
            fn(
                name,
                value,
                min_value=min_value,
                max_value=max_value,
                strictly_positive=strictly_positive,
                location=location,
            )
        except ParameterValidationError as exc:
            report.add_error(
                code="invalid_mix_parameter",
                location=location,
                message=str(exc),
                hint=exc.hint or f"Set {name} to a valid finite number.",
            )

    def _chk_pan_law(location: str, val: Any) -> None:
        try:
            validate_pan_law(val)
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_pan_law",
                location=location,
                message=str(exc),
                hint="Use a valid PanLaw (e.g. '-3db_compensated', '-3db', '-4.5db', '-6db', '0db').",
            )

    def _chk_pan_mode(location: str, val: Any) -> None:
        try:
            validate_pan_mode(val)
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_pan_mode",
                location=location,
                message=str(exc),
                hint="Use one of: balance, stereo, dual.",
            )

    _chk_pan_law("session.pan_law", getattr(session, "pan_law", "-3db_compensated"))
    _chk("session.master_gain_db", "Session.master_gain_db", session.master_gain_db)
    _chk(
        "session.master_width",
        "Session.master_width",
        session.master_width,
        min_value=0.0,
    )
    for v_name, vca in session.vca_groups.items():
        _chk(f"vca:{v_name}.fader_db", "VCAGroup.fader_db", vca.fader_db)

    for kind, mapping in (("track", session.tracks), ("bus", session.buses)):
        label = "Track" if kind == "track" else "Bus"
        for name, obj in mapping.items():
            _chk(f"{kind}:{name}.trim_db", f"{label}.trim_db", obj.trim_db)
            _chk(f"{kind}:{name}.fader_db", f"{label}.fader_db", obj.fader_db)
            _chk(f"{kind}:{name}.width", f"{label}.width", obj.width, min_value=0.0)
            _chk_pan_mode(
                f"{kind}:{name}.pan_mode", getattr(obj, "pan_mode", "balance")
            )
            if getattr(obj, "pan_law", None) is not None:
                _chk_pan_law(f"{kind}:{name}.pan_law", obj.pan_law)
            for pan_attr in ("pan", "pan_l", "pan_r"):
                _chk(
                    f"{kind}:{name}.{pan_attr}",
                    f"{label}.{pan_attr}",
                    getattr(obj, pan_attr),
                    min_value=-1.0,
                    max_value=1.0,
                )
            try:
                sends = _normalize_sends(obj.sends)
            except (TypeError, ValueError):
                sends = {}
            for send in sends.values():
                _chk(
                    f"{kind}:{name}.sends.{send.target}.gain_db",
                    "SendRoute.gain_db",
                    send.gain_db,
                )
                _chk_pan_mode(
                    f"{kind}:{name}.sends.{send.target}.pan_mode",
                    getattr(send, "pan_mode", "balance"),
                )
                send_pan_law = getattr(send, "pan_law", None)
                if send_pan_law is not None:
                    _chk_pan_law(
                        f"{kind}:{name}.sends.{send.target}.pan_law",
                        send_pan_law,
                    )

    for idx, route in enumerate(session.sidechains):
        if route.mode not in ("fullband", "multiband", "dynamic_eq"):
            report.add_error(
                code="invalid_sidechain_mode",
                location=f"sidechain[{idx}].mode",
                message=f"Unknown SidechainRoute mode '{route.mode}'.",
                hint="Use one of: fullband, multiband, dynamic_eq.",
            )
        if route.trigger_tap is not None and route.trigger_tap not in (
            "pre_fx",
            "post_fx",
            "bus",
        ):
            report.add_error(
                code="invalid_sidechain_trigger_tap",
                location=f"sidechain[{idx}].trigger_tap",
                message=f"Unknown SidechainRoute trigger_tap '{route.trigger_tap}'.",
                hint="Use one of: pre_fx, post_fx, bus, or None.",
            )
        _chk(
            f"sidechain[{idx}].threshold_db",
            "SidechainRoute.threshold_db",
            route.threshold_db,
        )
        for pos_attr in ("ratio", "attack_ms", "release_ms", "freq_hz", "q"):
            _chk(
                f"sidechain[{idx}].{pos_attr}",
                f"SidechainRoute.{pos_attr}",
                getattr(route, pos_attr),
                strictly_positive=True,
            )
        for nn_attr in ("max_depth_db", "max_cut_db"):
            _chk(
                f"sidechain[{idx}].{nn_attr}",
                f"SidechainRoute.{nn_attr}",
                getattr(route, nn_attr),
                min_value=0.0,
            )
        for opt_hz in ("low_hz", "high_hz", "key_hp_hz", "key_lp_hz"):
            _chk(
                f"sidechain[{idx}].{opt_hz}",
                f"SidechainRoute.{opt_hz}",
                getattr(route, opt_hz),
                strictly_positive=True,
                optional=True,
            )
        if (
            route.low_hz is not None
            and route.high_hz is not None
            and isinstance(route.low_hz, (int, float))
            and isinstance(route.high_hz, (int, float))
            and float(route.low_hz) >= float(route.high_hz)
        ):
            report.add_error(
                code="invalid_sidechain_band",
                location=f"sidechain[{idx}].low_hz",
                message=(
                    f"SidechainRoute.low_hz ({route.low_hz}) must be strictly less than "
                    f"high_hz ({route.high_hz})."
                ),
                hint="Set low_hz < high_hz for multiband sidechain ducking.",
            )
        if (
            route.key_hp_hz is not None
            and route.key_lp_hz is not None
            and isinstance(route.key_hp_hz, (int, float))
            and isinstance(route.key_lp_hz, (int, float))
            and float(route.key_hp_hz) >= float(route.key_lp_hz)
        ):
            report.add_error(
                code="invalid_sidechain_key_filter",
                location=f"sidechain[{idx}].key_hp_hz",
                message=(
                    f"SidechainRoute.key_hp_hz ({route.key_hp_hz}) must be strictly less than "
                    f"key_lp_hz ({route.key_lp_hz})."
                ),
                hint="Set key_hp_hz < key_lp_hz for the sidechain detector bandpass filter.",
            )


def validate_export_options_helper(
    report: Any,
    *,
    clip_guard: Any,
    dither: Any,
    report_curve_mode: Any,
) -> None:
    """Validate WAV clip_guard, dither, and report_curve_mode options."""
    try:
        _validate_wav_export_options(clip_guard, "auto")
    except (ValueError, TypeError) as exc:
        report.add_error(
            code="invalid_clip_guard",
            location="export.clip_guard",
            message=str(exc),
            hint="Use one of: limit, none, raise, warn.",
        )
    try:
        normalize_dither_mode(dither)
    except (ValueError, TypeError) as exc:
        report.add_error(
            code="invalid_dither_mode",
            location="export.dither",
            message=str(exc),
            hint="Use one of: auto, tpdf, none.",
        )
    try:
        _validate_curve_options(report_curve_mode)
    except (ValueError, TypeError) as exc:
        report.add_error(
            code="invalid_report_curve_mode",
            location="report.curve_mode",
            message=str(exc),
            hint="Use one of: full, downsampled, none.",
        )
