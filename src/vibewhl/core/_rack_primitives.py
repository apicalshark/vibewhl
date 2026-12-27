"""Shared Layer 1 rack macro and zone primitives for InstrumentRack and AudioEffectRack."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from vibewhl.core.errors import ParameterValidationError, TypeValidationError

if TYPE_CHECKING:
    from vibewhl.core.modulation import MacroRoute

MACRO_NAMES: tuple[str, ...] = tuple(f"macro_{i}" for i in range(1, 9))
_MACRO_NAME_SET: frozenset[str] = frozenset(MACRO_NAMES)


@runtime_checkable
class RackProtocol(Protocol):
    """Structural protocol satisfied by InstrumentRack, AudioEffectRack, and MidiFXRack."""

    def set_macro(self, macro: Any, value: float) -> Any:
        """Set a rack macro value in [0.0, 1.0]."""
        ...

    def bind_macro(self, macro: Any, target: str, *args: Any, **kwargs: Any) -> Any:
        """Bind a rack macro slot to a target parameter."""
        ...

    def to_preset(self, *args: Any, **kwargs: Any) -> Any:
        """Serialize this rack into a Preset."""
        ...

    def clone(self) -> Any:
        """Return a deep copy of this rack."""
        ...


def _normalize_macro_name(macro: str | int) -> str:
    """Normalize ``1..8`` or ``'macro_1'..'macro_8'`` to canonical macro slot name."""
    if isinstance(macro, bool):
        raise TypeValidationError(
            f"Invalid macro slot {macro!r}; expected macro_1..macro_8"
        )
    if isinstance(macro, (int, np.integer)):
        idx = int(macro)
        if 1 <= idx <= 8:
            return f"macro_{idx}"
        raise ParameterValidationError(
            f"Macro index out of range: {idx} (expected 1..8)"
        )
    raw = str(macro).strip().lower()
    if raw in _MACRO_NAME_SET:
        return raw
    if raw.isdigit():
        idx = int(raw)
        if 1 <= idx <= 8:
            return f"macro_{idx}"
    raise ParameterValidationError(
        f"Invalid macro slot {macro!r}; expected one of {', '.join(MACRO_NAMES)}"
    )


def _normalize_midi_range(
    value: tuple[int, int] | Sequence[int],
    field_name: str,
) -> tuple[int, int]:
    """Validate and normalize an inclusive ``(low, high)`` MIDI range in ``0..127``."""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ParameterValidationError(
            f"{field_name} must be a 2-tuple (low, high), got {value!r}"
        )
    lo_raw, hi_raw = value
    if isinstance(lo_raw, bool) or isinstance(hi_raw, bool):
        raise TypeValidationError(
            f"{field_name} bounds must be integers in 0..127, got {value!r}"
        )
    lo = int(lo_raw)
    hi = int(hi_raw)
    if not (0 <= lo <= 127 and 0 <= hi <= 127):
        raise ParameterValidationError(
            f"{field_name} bounds must be in 0..127, got ({lo}, {hi})"
        )
    if lo > hi:
        raise ParameterValidationError(
            f"{field_name} low ({lo}) must be <= high ({hi})"
        )
    return (lo, hi)


def _normalize_fade_margin(
    value: float | tuple[float, float] | Sequence[float] | None,
    field_name: str,
) -> tuple[float, float]:
    """Normalize a crossfade margin to a non-negative ``(fade_low, fade_high)`` tuple."""
    if value is None:
        return (0.0, 0.0)
    if isinstance(value, bool):
        raise TypeValidationError(
            f"{field_name} must be a non-negative number or 2-tuple, got {value!r}"
        )
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        if not math.isfinite(v) or v < 0.0:
            raise ParameterValidationError(
                f"{field_name} must be finite and >= 0, got {value!r}"
            )
        return (v, v)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        lo_raw, hi_raw = value
        if isinstance(lo_raw, bool) or isinstance(hi_raw, bool):
            raise ParameterValidationError(
                f"{field_name} must contain numbers, got {value!r}"
            )
        lo = float(lo_raw)
        hi = float(hi_raw)
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi < 0.0:
            raise ParameterValidationError(
                f"{field_name} values must be finite and >= 0, got {value!r}"
            )
        return (lo, hi)
    raise ParameterValidationError(
        f"{field_name} must be a non-negative number or 2-tuple, got {value!r}"
    )


def _zone_gain(
    value: float,
    lo: float,
    hi: float,
    fade_lo: float,
    fade_hi: float,
) -> float:
    """Compute smooth equal-power zone gain in ``[0.0, 1.0]`` for a scalar value."""
    if value < lo or value > hi:
        return 0.0
    gain = 1.0
    if fade_lo > 0.0 and value < lo + fade_lo:
        t = max(0.0, min(1.0, (value - lo) / fade_lo))
        gain *= math.sin(t * (math.pi * 0.5))
    if fade_hi > 0.0 and value > hi - fade_hi:
        t = max(0.0, min(1.0, (hi - value) / fade_hi))
        gain *= math.sin(t * (math.pi * 0.5))
    return gain


def _zone_gain_array(
    values: np.ndarray,
    lo: float,
    hi: float,
    fade_lo: float,
    fade_hi: float,
) -> np.ndarray:
    """Vectorized equal-power zone gain in ``[0.0, 1.0]`` for a 1-D control curve."""
    v = np.asarray(values, dtype=np.float64)
    in_range = (v >= lo) & (v <= hi)
    gain = np.where(in_range, 1.0, 0.0)
    if fade_lo > 0.0:
        mask_lo = in_range & (v < lo + fade_lo)
        if np.any(mask_lo):
            t = np.clip((v[mask_lo] - lo) / fade_lo, 0.0, 1.0)
            gain[mask_lo] *= np.sin(t * (np.pi * 0.5))
    if fade_hi > 0.0:
        mask_hi = in_range & (v > hi - fade_hi)
        if np.any(mask_hi):
            t = np.clip((hi - v[mask_hi]) / fade_hi, 0.0, 1.0)
            gain[mask_hi] *= np.sin(t * (np.pi * 0.5))
    return gain.astype(np.float32)


def _split_fx_target(rest: str) -> tuple[str, str]:
    """Parse ``fx:<stage>:<param>`` or ``fx.<stage>.<param>`` into ``(stage, param)``."""
    raw = rest.strip()
    low = raw.lower()
    if low.startswith(("fx:", "fx.")):
        tail = raw[3:].strip()
    else:
        raise ParameterValidationError(
            f"Invalid FX target {rest!r}; expected 'fx:<stage>:<param>' or 'fx.<stage>.<param>'"
        )
    if not tail:
        raise ParameterValidationError(
            f"FX target {rest!r} is missing stage and parameter names"
        )
    sep_indices = [idx for idx, ch in enumerate(tail) if ch in ".:"]
    if not sep_indices:
        raise ParameterValidationError(
            f"FX target {rest!r} must include both stage and parameter "
            "(e.g. 'fx:delay:mix' or 'fx.0.cutoff_hz')"
        )
    pos = sep_indices[0]
    stage_spec = tail[:pos].strip()
    param_spec = tail[pos + 1 :].strip()
    if not stage_spec or not param_spec:
        raise ParameterValidationError(
            f"FX target {rest!r} must include both stage and parameter "
            "(e.g. 'fx:delay:mix' or 'fx.0.cutoff_hz')"
        )
    return stage_spec, param_spec


@dataclass(init=False)
class MacroBinding:
    """Declarative mapping from a rack macro slot (``macro_1``..``macro_8``) to a target.

    Reuses :class:`~vibewhl.core.modulation.MacroRoute` range and power-curve math:
    ``mapped = min_value + (max_value - min_value) * (clip(v, 0, 1) ** curve)``.
    """

    macro: str
    target: str
    min_value: float = 0.0
    max_value: float = 1.0
    curve: float = 1.0
    layer: str | int | None = None
    enabled: bool = True

    def __init__(
        self,
        macro: str | int,
        target: str,
        min_value: float | None = None,
        max_value: float | None = None,
        *,
        curve: float = 1.0,
        layer: str | int | None = None,
        enabled: bool = True,
        min: float | None = None,
        max: float | None = None,
    ) -> None:
        self.macro = _normalize_macro_name(macro)
        target_str = str(target).strip()
        if not target_str:
            raise ParameterValidationError(
                "MacroBinding target must be a non-empty string"
            )
        lo = (
            min
            if min_value is None and min is not None
            else (min_value if min_value is not None else 0.0)
        )
        hi = (
            max
            if max_value is None and max is not None
            else (max_value if max_value is not None else 1.0)
        )
        from vibewhl.core.modulation import MacroRoute

        route = MacroRoute(
            target=target_str,
            min_value=float(lo),
            max_value=float(hi),
            curve=float(curve),
            enabled=bool(enabled),
        )
        self.target = route.target
        self.min_value = route.min_value
        self.max_value = route.max_value
        self.curve = route.curve
        self.layer = layer
        self.enabled = route.enabled

    @property
    def min(self) -> float:
        return self.min_value

    @property
    def max(self) -> float:
        return self.max_value

    def to_macro_route(self) -> MacroRoute:
        """Return an equivalent :class:`MacroRoute` carrying range, curve, and enabled state."""
        from vibewhl.core.modulation import MacroRoute

        return MacroRoute(
            target=self.target,
            min_value=self.min_value,
            max_value=self.max_value,
            curve=self.curve,
            enabled=self.enabled,
        )

    def map_value(self, macro_value: float) -> float:
        """Map a scalar normalized macro value ``0..1`` through this binding's curve."""
        v = float(np.clip(float(macro_value), 0.0, 1.0))
        shaped = v**self.curve
        return float(self.min_value + (self.max_value - self.min_value) * shaped)

    def map_curve(self, macro_curve: np.ndarray) -> np.ndarray:
        """Map a 1-D normalized ``[0, 1]`` macro curve through this binding's curve."""
        v = np.clip(np.asarray(macro_curve, dtype=np.float64), 0.0, 1.0)
        shaped = np.power(v, self.curve)
        out = self.min_value + (self.max_value - self.min_value) * shaped
        return out.astype(np.float32)


__all__ = [
    "MACRO_NAMES",
    "_MACRO_NAME_SET",
    "MacroBinding",
    "_normalize_fade_margin",
    "_normalize_macro_name",
    "_normalize_midi_range",
    "_split_fx_target",
    "_zone_gain",
    "_zone_gain_array",
]
