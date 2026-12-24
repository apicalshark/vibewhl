"""Leaf send-routing types and normalization helpers shared by session and dawproject."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from vibewhl.core.buffer import (
    PanLaw,
    PanMode,
    validate_pan_law,
    validate_pan_mode,
)
from vibewhl.core.errors import (
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
    validate_optional_finite_float,
)

__all__ = [
    "SendRoute",
    "SendTap",
    "SendsSpec",
    "_normalize_sends",
]

SendTap = Literal["pre_fx", "pre_fader", "post_fader"]
_VALID_SEND_TAPS: frozenset[str] = frozenset({"pre_fx", "pre_fader", "post_fader"})


@dataclass
class SendRoute:
    """Send from a Track/Bus to another Bus/Aux with 3-point tap, mute, pan, and sidechain_only.

    - ``pre_fader=True`` taps the channel before its fader (gain/width/pan and
      volume automation), so fader moves do not change the send level.
    - ``tap`` supports ``"pre_fx"``, ``"pre_fader"``, and ``"post_fader"``.
    - ``sidechain_only=True`` routes the signal only into the target's
      sidechain/trigger path (level-0) without adding audible signal to the
      target bus.
    """

    target: str = ""
    gain_db: float = 0.0
    pre_fader: bool = False
    tap: SendTap | None = None
    mute: bool = False
    sidechain_only: bool = False
    pan: float | None = None
    pan_mode: PanMode = "balance"
    pan_law: PanLaw | None = None
    pan_l: float | None = None
    pan_r: float | None = None

    def __post_init__(self) -> None:
        self.target = str(self.target)
        self.gain_db = validate_finite_float("SendRoute.gain_db", self.gain_db)
        self.mute = bool(self.mute)
        if self.tap is None:
            self.pre_fader = bool(self.pre_fader)
            self.tap = "pre_fader" if self.pre_fader else "post_fader"
        else:
            tap_norm = str(self.tap).strip().lower()
            if tap_norm not in _VALID_SEND_TAPS:
                raise ParameterValidationError(
                    f"SendRoute.tap must be one of {sorted(_VALID_SEND_TAPS)}, got {self.tap!r}",
                    parameter="tap",
                    value=self.tap,
                )
            self.tap = tap_norm  # type: ignore[assignment]
            self.pre_fader = tap_norm in ("pre_fx", "pre_fader")
        self.sidechain_only = bool(self.sidechain_only)
        self.pan_mode = validate_pan_mode(self.pan_mode)
        if self.pan_law is not None:
            self.pan_law = validate_pan_law(self.pan_law)
        self.pan = validate_optional_finite_float(
            "SendRoute.pan", self.pan, min_value=-1.0, max_value=1.0
        )
        self.pan_l = validate_optional_finite_float(
            "SendRoute.pan_l", self.pan_l, min_value=-1.0, max_value=1.0
        )
        self.pan_r = validate_optional_finite_float(
            "SendRoute.pan_r", self.pan_r, min_value=-1.0, max_value=1.0
        )


SendsSpec = Mapping[str, Any] | Sequence[SendRoute] | None


def _normalize_sends(sends: SendsSpec) -> dict[str, SendRoute]:
    """Normalize dict/sequence send specifications into ordered SendRoutes."""
    out: dict[str, SendRoute] = {}
    if sends is None:
        return out
    if isinstance(sends, Mapping):
        for key, value in sends.items():
            key_s = str(key)
            if isinstance(value, SendRoute):
                route = SendRoute(
                    target=value.target or key_s,
                    gain_db=value.gain_db,
                    pre_fader=value.pre_fader,
                    tap=value.tap,
                    mute=value.mute,
                    sidechain_only=value.sidechain_only,
                    pan=value.pan,
                    pan_mode=value.pan_mode,
                    pan_law=value.pan_law,
                    pan_l=value.pan_l,
                    pan_r=value.pan_r,
                )
                out[route.target] = route
            elif isinstance(value, (int, float, np.floating)):
                out[key_s] = SendRoute(target=key_s, gain_db=float(value))
            elif isinstance(value, (tuple, list)) and len(value) >= 1:
                # Convenience tuple form: (gain_db, pre_fader[, sidechain_only[, pan]])
                gain = float(value[0])
                pre = bool(value[1]) if len(value) > 1 else False
                sc = bool(value[2]) if len(value) > 2 else False
                send_pan = (
                    float(value[3]) if len(value) > 3 and value[3] is not None else None
                )
                out[key_s] = SendRoute(
                    target=key_s,
                    gain_db=gain,
                    pre_fader=pre,
                    sidechain_only=sc,
                    pan=send_pan,
                )
            elif isinstance(value, Mapping):
                raw_pan = value.get("pan")
                raw_pan_l = value.get("pan_l")
                raw_pan_r = value.get("pan_r")
                route = SendRoute(
                    target=str(value.get("target", key_s) or key_s),
                    gain_db=float(value.get("gain_db", value.get("gain", 0.0))),
                    pre_fader=bool(value.get("pre_fader", value.get("pre", False))),
                    tap=value.get("tap"),
                    mute=bool(value.get("mute", False)),
                    sidechain_only=bool(
                        value.get("sidechain_only", value.get("sidechain", False))
                    ),
                    pan=None if raw_pan is None else float(raw_pan),
                    pan_mode=value.get("pan_mode", "balance"),
                    pan_law=value.get("pan_law"),
                    pan_l=None if raw_pan_l is None else float(raw_pan_l),
                    pan_r=None if raw_pan_r is None else float(raw_pan_r),
                )
                out[route.target] = route
            else:
                raise TypeValidationError(
                    f"Invalid send spec for '{key}': {type(value).__name__}",
                    parameter="sends",
                    actual_type=type(value).__name__,
                )
        return out
    for item in sends:
        if not isinstance(item, SendRoute):
            raise TypeValidationError(
                f"sends sequence must contain SendRoute, got {type(item).__name__}",
                parameter="sends",
                actual_type=type(item).__name__,
            )
        route = SendRoute(
            target=item.target,
            gain_db=item.gain_db,
            pre_fader=item.pre_fader,
            tap=item.tap,
            mute=item.mute,
            sidechain_only=item.sidechain_only,
            pan=item.pan,
            pan_mode=item.pan_mode,
            pan_law=item.pan_law,
            pan_l=item.pan_l,
            pan_r=item.pan_r,
        )
        out[route.target] = route
    return out
