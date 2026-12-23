"""Multi-instrument rack container conforming to ``InstrumentProtocol``.

``InstrumentRack`` layers any number of ``InstrumentProtocol`` engines (including
nested ``InstrumentRack`` instances) on a single ``Track`` with:

- Key splits, velocity splits, and continuous ``chain_selector`` zones with
  optional smooth equal-power crossfade margins
- Per-layer ``MidiFXChain`` (run after zone filtering) and per-layer ``FXChain``
  (run on the layer's rendered audio before summing)
- Per-layer mixer controls (``gain_db``, constant-power ``pan``, ``mute``, ``solo``)
- Optional rack-level post ``FXChain``
- An 8-slot macro surface (``macro_1``..``macro_8``) plus ``chain_selector``
  exposed through ``parameter_specs()`` / ``parameter_defaults()`` so ``Session``
  automation and macros target ``synth:macro_1``..``synth:macro_8`` and
  ``synth:chain_selector`` directly
- Declarative ``MacroBinding`` routes reusing ``MacroRoute`` range/curve math to
  drive child instrument parameters, layer ``gain_db``/``pan``, per-layer FX
  parameters, rack post-FX parameters, and ``chain_selector``
- Lossless JSON ``Preset`` round-tripping via ``to_preset()`` / ``from_preset()``
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments.protocol import (
    ExpressiveInstrumentMixin,
    InstrumentProtocol,
    ParameterSpec,
)

if TYPE_CHECKING:
    from vibewhl.core.modulation import MacroRoute
    from vibewhl.core.presets import Preset
    from vibewhl.fx.chain import FXChain

MACRO_NAMES: tuple[str, ...] = tuple(f"macro_{i}" for i in range(1, 9))
_MACRO_NAME_SET: frozenset[str] = frozenset(MACRO_NAMES)


def _normalize_macro_name(macro: str | int) -> str:
    """Normalize ``1..8`` or ``'macro_1'..'macro_8'`` to canonical macro slot name."""
    if isinstance(macro, bool):
        raise TypeError(f"Invalid macro slot {macro!r}; expected macro_1..macro_8")
    if isinstance(macro, (int, np.integer)):
        idx = int(macro)
        if 1 <= idx <= 8:
            return f"macro_{idx}"
        raise ValueError(f"Macro index out of range: {idx} (expected 1..8)")
    raw = str(macro).strip().lower()
    if raw in _MACRO_NAME_SET:
        return raw
    if raw.isdigit():
        idx = int(raw)
        if 1 <= idx <= 8:
            return f"macro_{idx}"
    raise ValueError(
        f"Invalid macro slot {macro!r}; expected one of {', '.join(MACRO_NAMES)}"
    )


def _normalize_midi_range(
    value: tuple[int, int] | Sequence[int],
    field_name: str,
) -> tuple[int, int]:
    """Validate and normalize an inclusive ``(low, high)`` MIDI range in ``0..127``."""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{field_name} must be a 2-tuple (low, high), got {value!r}")
    lo_raw, hi_raw = value
    if isinstance(lo_raw, bool) or isinstance(hi_raw, bool):
        raise TypeError(
            f"{field_name} bounds must be integers in 0..127, got {value!r}"
        )
    lo = int(lo_raw)
    hi = int(hi_raw)
    if not (0 <= lo <= 127 and 0 <= hi <= 127):
        raise ValueError(f"{field_name} bounds must be in 0..127, got ({lo}, {hi})")
    if lo > hi:
        raise ValueError(f"{field_name} low ({lo}) must be <= high ({hi})")
    return (lo, hi)


def _normalize_fade_margin(
    value: float | tuple[float, float] | Sequence[float] | None,
    field_name: str,
) -> tuple[float, float]:
    """Normalize a crossfade margin to a non-negative ``(fade_low, fade_high)`` tuple."""
    if value is None:
        return (0.0, 0.0)
    if isinstance(value, bool):
        raise TypeError(
            f"{field_name} must be a non-negative number or 2-tuple, got {value!r}"
        )
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"{field_name} must be finite and >= 0, got {value!r}")
        return (v, v)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        lo_raw, hi_raw = value
        if isinstance(lo_raw, bool) or isinstance(hi_raw, bool):
            raise ValueError(f"{field_name} must contain numbers, got {value!r}")
        lo = float(lo_raw)
        hi = float(hi_raw)
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi < 0.0:
            raise ValueError(
                f"{field_name} values must be finite and >= 0, got {value!r}"
            )
        return (lo, hi)
    raise ValueError(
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
        raise ValueError(
            f"Invalid FX target {rest!r}; expected 'fx:<stage>:<param>' or 'fx.<stage>.<param>'"
        )
    if not tail:
        raise ValueError(f"FX target {rest!r} is missing stage and parameter names")
    # Split on the first separator (':' or '.') for stage, remainder is param.
    sep_indices = [idx for idx, ch in enumerate(tail) if ch in ".:"]
    if not sep_indices:
        raise ValueError(
            f"FX target {rest!r} must include both stage and parameter "
            "(e.g. 'fx:delay:mix' or 'fx.0.cutoff_hz')"
        )
    pos = sep_indices[0]
    stage_spec = tail[:pos].strip()
    param_spec = tail[pos + 1 :].strip()
    if not stage_spec or not param_spec:
        raise ValueError(
            f"FX target {rest!r} must include both stage and parameter "
            "(e.g. 'fx:delay:mix' or 'fx.0.cutoff_hz')"
        )
    return stage_spec, param_spec


@dataclass(init=False)
class MacroBinding:
    """Declarative mapping from a rack macro slot (``macro_1``..``macro_8``) to a target.

    Reuses :class:`~vibewhl.core.modulation.MacroRoute` range and power-curve math:
    ``mapped = min_value + (max_value - min_value) * (clip(v, 0, 1) ** curve)``.

    Supported targets:
    - ``"chain_selector"`` (rack chain selector, ``0..127``)
    - ``"fx:<stage>:<param>"`` / ``"fx.<stage>.<param>"`` (rack post-FX stage parameter)
    - ``"<layer>.<param>"`` or ``layer="<layer>", target="<param>"`` (child instrument param)
    - ``"<layer>.gain_db"`` / ``"<layer>.pan"`` (layer mixer gain or pan)
    - ``"<layer>.fx:<stage>:<param>"`` / ``"<layer>.fx.<stage>.<param>"`` (layer FX param)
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
            raise ValueError("MacroBinding target must be a non-empty string")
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
        # Validate range & curve through MacroRoute so math/invariants stay unified.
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


@dataclass
class RackLayer:
    """Single parallel instrument chain inside an :class:`InstrumentRack`."""

    instrument: InstrumentProtocol
    name: str = ""
    key_range: tuple[int, int] = (0, 127)
    velocity_range: tuple[int, int] = (0, 127)
    selector_range: tuple[int, int] = (0, 127)
    key_fade: tuple[float, float] = (0.0, 0.0)
    velocity_fade: tuple[float, float] = (0.0, 0.0)
    selector_fade: tuple[float, float] = (0.0, 0.0)
    midi_fx: MidiFXChain | None = None
    fx: FXChain | None = None
    gain_db: float = 0.0
    pan: float = 0.0
    mute: bool = False
    solo: bool = False

    if TYPE_CHECKING:

        def __init__(
            self,
            instrument: InstrumentProtocol,
            name: str = "",
            key_range: tuple[int, int] = (0, 127),
            velocity_range: tuple[int, int] = (0, 127),
            selector_range: tuple[int, int] = (0, 127),
            key_fade: tuple[float, float] | float = (0.0, 0.0),
            velocity_fade: tuple[float, float] | float = (0.0, 0.0),
            selector_fade: tuple[float, float] | float = (0.0, 0.0),
            midi_fx: MidiFXChain | None = None,
            fx: FXChain | None = None,
            gain_db: float = 0.0,
            pan: float = 0.0,
            mute: bool = False,
            solo: bool = False,
        ) -> None: ...

    def __post_init__(self) -> None:
        if not isinstance(self.instrument, InstrumentProtocol):
            raise TypeError(
                f"RackLayer.instrument must implement InstrumentProtocol, "
                f"got {type(self.instrument).__name__}"
            )
        self.name = str(self.name).strip()
        self.key_range = _normalize_midi_range(self.key_range, "key_range")
        self.velocity_range = _normalize_midi_range(
            self.velocity_range, "velocity_range"
        )
        self.selector_range = _normalize_midi_range(
            self.selector_range, "selector_range"
        )
        self.key_fade = _normalize_fade_margin(self.key_fade, "key_fade")
        self.velocity_fade = _normalize_fade_margin(self.velocity_fade, "velocity_fade")
        self.selector_fade = _normalize_fade_margin(self.selector_fade, "selector_fade")
        if self.midi_fx is not None and not isinstance(self.midi_fx, MidiFXChain):
            raise TypeError(
                f"RackLayer.midi_fx must be a MidiFXChain or None, got {type(self.midi_fx).__name__}"
            )
        if self.fx is not None:
            from vibewhl.fx.chain import FXChain

            if not isinstance(self.fx, FXChain):
                raise TypeError(
                    f"RackLayer.fx must be an FXChain or None, got {type(self.fx).__name__}"
                )
        self.gain_db = float(self.gain_db)
        if not math.isfinite(self.gain_db):
            raise ValueError(f"RackLayer.gain_db must be finite, got {self.gain_db}")
        self.pan = float(self.pan)
        if not math.isfinite(self.pan) or not (-1.0 <= self.pan <= 1.0):
            raise ValueError(f"RackLayer.pan must be in [-1.0, 1.0], got {self.pan}")
        self.mute = bool(self.mute)
        self.solo = bool(self.solo)


@dataclass(frozen=True)
class _ResolvedBinding:
    """Validated internal routing target for a :class:`MacroBinding`."""

    binding: MacroBinding
    kind: str  # "chain_selector" | "rack_fx" | "layer_gain" | "layer_pan" | "layer_fx" | "layer_param"
    layer_idx: int | None = None
    stage_idx: int | None = None
    param_name: str | None = None


def _render_child_instrument(
    instrument: InstrumentProtocol,
    notes: list[NoteEvent],
    *,
    timeline: Timeline,
    duration_seconds: float,
    cc_events: list[CCEvent] | None,
    pitch_bends: list[PitchBendEvent] | None,
    tuning: Any | None,
    param_automation: dict[str, np.ndarray] | None,
) -> AudioBuffer:
    """Invoke a child instrument's ``render()`` passing only accepted keyword args."""
    render_fn = instrument.render
    params = inspect.signature(render_fn).parameters
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if "timeline" in params or accepts_any:
        kwargs["timeline"] = timeline
    if "duration_seconds" in params or accepts_any:
        kwargs["duration_seconds"] = float(duration_seconds)
    elif "duration_beats" in params:
        kwargs["duration_beats"] = timeline.seconds_to_beats(float(duration_seconds))
    if "tail_seconds" in params or accepts_any:
        kwargs["tail_seconds"] = 0.0
    if cc_events and ("cc_events" in params or accepts_any):
        kwargs["cc_events"] = list(cc_events)
    if pitch_bends and ("pitch_bends" in params or accepts_any):
        kwargs["pitch_bends"] = list(pitch_bends)
    if tuning is not None and ("tuning" in params or accepts_any):
        kwargs["tuning"] = tuning
    if param_automation and ("param_automation" in params or accepts_any):
        kwargs["param_automation"] = dict(param_automation)

    buf = render_fn(notes, **kwargs)
    if not isinstance(buf, AudioBuffer):
        raise TypeError(
            f"{type(instrument).__name__}.render() returned {type(buf).__name__}, expected AudioBuffer"
        )
    return buf


class InstrumentRack(ExpressiveInstrumentMixin):
    """Multi-instrument parallel rack container conforming to ``InstrumentProtocol``.

    Stack heterogeneous instruments (including nested ``InstrumentRack`` instances)
    on a single ``Track``, split notes across key/velocity/selector zones with
    smooth equal-power crossfades, process each layer with optional ``MidiFXChain``
    and ``FXChain``, and drive child parameters from 8 rack macros (``macro_1``..
    ``macro_8``) plus ``chain_selector``.
    """

    def __init__(
        self,
        layers: Sequence[RackLayer | InstrumentProtocol] | None = None,
        *,
        name: str = "instrument_rack",
        fx: FXChain | None = None,
        macros: Mapping[str | int, float] | None = None,
        macro_bindings: Sequence[MacroBinding] | None = None,
        chain_selector: float = 0.0,
    ) -> None:
        self.name: str = str(name).strip() or "instrument_rack"
        if fx is not None:
            from vibewhl.fx.chain import FXChain

            if not isinstance(fx, FXChain):
                raise TypeError(
                    f"InstrumentRack.fx must be an FXChain or None, got {type(fx).__name__}"
                )
        self.fx: FXChain | None = fx
        self.layers: list[RackLayer] = []
        self.macros: dict[str, float] = {m: 0.0 for m in MACRO_NAMES}
        if macros:
            for k, v in macros.items():
                self.set_macro(k, float(v))
        self.chain_selector: float = 0.0
        self.set_chain_selector(float(chain_selector))
        self.macro_bindings: list[MacroBinding] = []

        if layers:
            for item in layers:
                self.add_layer(item)
        if macro_bindings:
            for binding in macro_bindings:
                self.add_macro_binding(binding)

    def inspect(self, _seen: set[int] | None = None) -> dict[str, Any]:
        """Return read-only structural metadata for InstrumentRack with cycle protection."""
        seen = set() if _seen is None else set(_seen)
        if id(self) in seen:
            return {"name": self.name, "cycle": True}
        seen.add(id(self))
        layers_info: list[dict[str, Any]] = []
        for idx, layer in enumerate(self.layers):
            inst = layer.instrument
            inst_info: dict[str, Any] = {"class": type(inst).__name__}
            if isinstance(inst, InstrumentRack):
                inst_info.update(inst.inspect(_seen=seen))
            elif hasattr(inst, "inspect") and callable(inst.inspect):
                extra = inst.inspect()
                if isinstance(extra, Mapping):
                    inst_info.update(extra)
            layers_info.append(
                {
                    "index": idx,
                    "name": layer.name,
                    "instrument": inst_info,
                    "gain_db": float(layer.gain_db),
                    "pan": float(layer.pan),
                    "mute": bool(layer.mute),
                    "solo": bool(layer.solo),
                    "key_range": [int(layer.key_range[0]), int(layer.key_range[1])],
                    "velocity_range": [
                        int(layer.velocity_range[0]),
                        int(layer.velocity_range[1]),
                    ],
                    "selector_range": [
                        int(layer.selector_range[0]),
                        int(layer.selector_range[1]),
                    ],
                    "has_fx": layer.fx is not None,
                    "has_midi_fx": layer.midi_fx is not None,
                }
            )
        return {
            "name": self.name,
            "layer_count": len(self.layers),
            "layers": layers_info,
            "macros": {k: float(v) for k, v in self.macros.items()},
            "chain_selector": float(self.chain_selector),
            "macro_binding_count": len(self.macro_bindings),
            "has_fx": self.fx is not None,
        }

    # ------------------------------------------------------------------ Layer management

    def _next_auto_layer_name(self) -> str:
        existing = {layer.name for layer in self.layers}
        idx = len(self.layers)
        while f"layer_{idx}" in existing:
            idx += 1
        return f"layer_{idx}"

    def add_layer(
        self,
        layer_or_instrument: RackLayer | InstrumentProtocol,
        *,
        name: str | None = None,
        key_range: tuple[int, int] = (0, 127),
        velocity_range: tuple[int, int] = (0, 127),
        selector_range: tuple[int, int] = (0, 127),
        key_fade: tuple[float, float] | float = (0.0, 0.0),
        velocity_fade: tuple[float, float] | float = (0.0, 0.0),
        selector_fade: tuple[float, float] | float = (0.0, 0.0),
        midi_fx: MidiFXChain | None = None,
        fx: FXChain | None = None,
        gain_db: float = 0.0,
        pan: float = 0.0,
        mute: bool = False,
        solo: bool = False,
    ) -> RackLayer:
        """Append a :class:`RackLayer` (or wrap an ``InstrumentProtocol`` engine) to this rack."""
        if isinstance(layer_or_instrument, RackLayer):
            layer = layer_or_instrument
            if name is not None:
                layer.name = str(name).strip()
        elif isinstance(layer_or_instrument, InstrumentProtocol):
            layer = RackLayer(
                instrument=layer_or_instrument,
                name=name or "",
                key_range=key_range,
                velocity_range=velocity_range,
                selector_range=selector_range,
                key_fade=key_fade,
                velocity_fade=velocity_fade,
                selector_fade=selector_fade,
                midi_fx=midi_fx,
                fx=fx,
                gain_db=gain_db,
                pan=pan,
                mute=mute,
                solo=solo,
            )
        else:
            raise TypeError(
                "add_layer() expects a RackLayer or InstrumentProtocol, "
                f"got {type(layer_or_instrument).__name__}"
            )
        if not layer.name:
            layer.name = self._next_auto_layer_name()
        if any(existing.name == layer.name for existing in self.layers):
            raise ValueError(
                f"InstrumentRack '{self.name}' already has a layer named '{layer.name}'"
            )
        self.layers.append(layer)
        return layer

    def _resolve_layer_index(self, key: int | str) -> int:
        if isinstance(key, bool):
            raise TypeError(f"Invalid layer identifier {key!r}")
        if isinstance(key, (int, np.integer)):
            idx = int(key)
            if idx < 0:
                idx += len(self.layers)
            if not (0 <= idx < len(self.layers)):
                raise ValueError(
                    f"Layer index {key} out of range (rack '{self.name}' has {len(self.layers)} layers)"
                )
            return idx
        name_str = str(key).strip()
        for idx, layer in enumerate(self.layers):
            if layer.name == name_str:
                return idx
        low = name_str.lower()
        for idx, layer in enumerate(self.layers):
            if layer.name.lower() == low:
                return idx
        if name_str.isdigit():
            return self._resolve_layer_index(int(name_str))
        avail = ", ".join(layer.name for layer in self.layers) or "(none)"
        raise ValueError(
            f"InstrumentRack '{self.name}' has no layer '{key}'. Available layers: {avail}"
        )

    def get_layer(self, key: int | str) -> RackLayer:
        """Return a :class:`RackLayer` by name or index."""
        return self.layers[self._resolve_layer_index(key)]

    def remove_layer(self, key: int | str) -> RackLayer:
        """Remove and return a :class:`RackLayer` by name or index."""
        return self.layers.pop(self._resolve_layer_index(key))

    # ------------------------------------------------------------------ Macros & bindings

    def set_macro(self, macro: str | int, value: float) -> InstrumentRack:
        """Set a macro knob value (clamped to ``0.0..1.0``)."""
        slot = _normalize_macro_name(macro)
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"Macro '{slot}' value must be finite, got {value!r}")
        self.macros[slot] = float(np.clip(v, 0.0, 1.0))
        return self

    def set_chain_selector(self, value: float) -> InstrumentRack:
        """Set the rack ``chain_selector`` position (clamped to ``0.0..127.0``)."""
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"chain_selector must be finite, got {value!r}")
        self.chain_selector = float(np.clip(v, 0.0, 127.0))
        return self

    def _validate_fx_stage_param(
        self,
        chain: FXChain | None,
        stage_spec: str,
        param_spec: str,
        *,
        owner_label: str,
    ) -> tuple[int, str]:
        if chain is None or len(chain.stages) == 0:
            raise ValueError(
                f"MacroBinding target '{stage_spec}:{param_spec}' requires an FXChain "
                f"with stages on {owner_label}, but none is configured"
            )
        try:
            stage_idx = chain._resolve_stage_index(stage_spec)
        except (IndexError, KeyError, ValueError) as exc:
            avail_stages = ", ".join(
                f"{i}:{st.name}" for i, st in enumerate(chain.stages)
            )
            raise ValueError(
                f"MacroBinding FX stage '{stage_spec}' not found on {owner_label}. "
                f"Available stages: {avail_stages}"
            ) from exc
        slot = chain.stages[stage_idx]
        canon = slot.param_name(param_spec)
        try:
            slot.get_param(canon)
        except (KeyError, TypeError, ValueError) as exc:
            avail_params = ", ".join(sorted(slot.params)) or "(none)"
            raise ValueError(
                f"FX stage '{slot.name}' on {owner_label} has no automatable parameter "
                f"'{param_spec}'. Available: {avail_params}"
            ) from exc
        return stage_idx, canon

    def _resolve_binding(self, binding: MacroBinding) -> _ResolvedBinding:
        target = binding.target.strip()
        low = target.lower()

        if binding.layer is None:
            if low == "chain_selector":
                return _ResolvedBinding(binding=binding, kind="chain_selector")
            if low.startswith(("fx:", "fx.")):
                stage_spec, param_spec = _split_fx_target(target)
                stage_idx, canon_param = self._validate_fx_stage_param(
                    self.fx,
                    stage_spec,
                    param_spec,
                    owner_label=f"rack '{self.name}'",
                )
                return _ResolvedBinding(
                    binding=binding,
                    kind="rack_fx",
                    stage_idx=stage_idx,
                    param_name=canon_param,
                )

            # Parse "<layer>.<rest>" or "<layer>:<rest>" using longest matching layer name.
            matched_idx: int | None = None
            matched_rest: str | None = None
            best_len = -1
            for idx, layer in enumerate(self.layers):
                lname = layer.name
                for sep in (".", ":"):
                    prefix = lname + sep
                    if (
                        target.startswith(prefix) or low.startswith(prefix.lower())
                    ) and len(lname) > best_len:
                        matched_idx = idx
                        matched_rest = target[len(prefix) :].strip()
                        best_len = len(lname)

            if matched_idx is None:
                # Fallback: "<index>.<rest>" or "<index>:<rest>"
                sep_indices = [i for i, ch in enumerate(target) if ch in ".:"]
                if sep_indices:
                    pos = sep_indices[0]
                    head = target[:pos].strip()
                    tail = target[pos + 1 :].strip()
                    matched_idx = self._resolve_layer_index(head)
                    matched_rest = tail
                else:
                    avail = ", ".join(layer.name for layer in self.layers) or "(none)"
                    raise ValueError(
                        f"Invalid MacroBinding target '{target}' on rack '{self.name}'. "
                        f"Expected 'chain_selector', 'fx:<stage>:<param>', or '<layer>.<param>' "
                        f"(available layers: {avail})"
                    )
            layer_idx = matched_idx
            rest = matched_rest or ""
        else:
            layer_idx = self._resolve_layer_index(binding.layer)
            rest = target

        if not rest:
            raise ValueError(
                f"MacroBinding target '{target}' is missing a parameter name for layer "
                f"'{self.layers[layer_idx].name}'"
            )

        layer = self.layers[layer_idx]
        rest_low = rest.lower()
        if rest_low == "gain_db":
            return _ResolvedBinding(
                binding=binding, kind="layer_gain", layer_idx=layer_idx
            )
        if rest_low == "pan":
            return _ResolvedBinding(
                binding=binding, kind="layer_pan", layer_idx=layer_idx
            )
        if rest_low.startswith(("fx:", "fx.")):
            stage_spec, param_spec = _split_fx_target(rest)
            stage_idx, canon_param = self._validate_fx_stage_param(
                layer.fx,
                stage_spec,
                param_spec,
                owner_label=f"layer '{layer.name}'",
            )
            return _ResolvedBinding(
                binding=binding,
                kind="layer_fx",
                layer_idx=layer_idx,
                stage_idx=stage_idx,
                param_name=canon_param,
            )

        # Strip optional synth:/inst: prefix for child instrument parameter.
        inst_param = rest
        for prefix in (
            "synth:",
            "synth.",
            "inst:",
            "inst.",
            "instrument:",
            "instrument.",
        ):
            if rest_low.startswith(prefix):
                inst_param = rest[len(prefix) :].strip()
                break
        if not inst_param:
            raise ValueError(
                f"MacroBinding target '{target}' is missing a parameter name for layer '{layer.name}'"
            )

        specs = layer.instrument.parameter_specs()
        if not specs:
            defaults = layer.instrument.parameter_defaults()
            spec_names = list(defaults.keys())
        else:
            spec_names = list(specs.keys())

        canon_inst_param: str | None = None
        if inst_param in spec_names:
            canon_inst_param = inst_param
        else:
            lower_map = {n.lower(): n for n in spec_names}
            if inst_param.lower() in lower_map:
                canon_inst_param = lower_map[inst_param.lower()]
            elif inst_param.lower() == "cutoff" and "cutoff_hz" in lower_map:
                canon_inst_param = lower_map["cutoff_hz"]

        if canon_inst_param is None:
            avail = ", ".join(sorted(spec_names)) or "(none)"
            raise ValueError(
                f"Layer '{layer.name}' ({type(layer.instrument).__name__}) has no automatable "
                f"parameter '{inst_param}'. Available: {avail}"
            )
        return _ResolvedBinding(
            binding=binding,
            kind="layer_param",
            layer_idx=layer_idx,
            param_name=canon_inst_param,
        )

    def validate_bindings(self) -> list[_ResolvedBinding]:
        """Validate all macro bindings against current layers, instruments, and FX stages."""
        return [self._resolve_binding(b) for b in self.macro_bindings]

    def add_macro_binding(self, binding: MacroBinding) -> MacroBinding:
        """Validate and register a :class:`MacroBinding` on this rack."""
        if not isinstance(binding, MacroBinding):
            raise TypeError(
                f"add_macro_binding() expects a MacroBinding, got {type(binding).__name__}"
            )
        self._resolve_binding(binding)
        self.macro_bindings.append(binding)
        return binding

    def bind_macro(
        self,
        macro: str | int,
        target: str,
        min_value: float = 0.0,
        max_value: float = 1.0,
        *,
        curve: float = 1.0,
        layer: str | int | None = None,
        enabled: bool = True,
    ) -> MacroBinding:
        """Create, validate, and register a :class:`MacroBinding`."""
        binding = MacroBinding(
            macro=macro,
            target=target,
            min_value=min_value,
            max_value=max_value,
            curve=curve,
            layer=layer,
            enabled=enabled,
        )
        return self.add_macro_binding(binding)

    # ------------------------------------------------------------------ InstrumentProtocol

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        """Expose ``macro_1``..``macro_8`` (0..1) and ``chain_selector`` (0..127)."""
        specs: dict[str, ParameterSpec] = {
            name: ParameterSpec(
                name=name,
                default=self.macros[name],
                min_value=0.0,
                max_value=1.0,
                description=f"InstrumentRack macro control {name}",
            )
            for name in MACRO_NAMES
        }
        specs["chain_selector"] = ParameterSpec(
            name="chain_selector",
            default=self.chain_selector,
            min_value=0.0,
            max_value=127.0,
            description="InstrumentRack chain selector position (0..127)",
        )
        return specs

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        """Render all active rack layers in parallel, applying zones, FX, and macros."""
        tl = timeline or Timeline(bpm=120.0)
        note_list = list(notes)

        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(float(duration_beats)) + float(tail_seconds)
        elif note_list:
            max_end_s = max(
                tl.note_start_seconds(n) + tl.note_duration_seconds(n)
                for n in note_list
            )
            total_sec = max_end_s + max(0.5, float(tail_seconds))
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0:
            return AudioBuffer.silence(0)

        # Validate & evaluate rack-level param_automation (macro_1..macro_8, chain_selector).
        auto = self._evaluate_param_automation(param_automation, tl, total_samples)
        resolved_bindings = self.validate_bindings()

        macro_curves: dict[str, np.ndarray] = {
            name: (
                auto[name]
                if name in auto
                else np.full(total_samples, self.macros[name], dtype=np.float32)
            )
            for name in MACRO_NAMES
        }

        direct_selector = "chain_selector" in auto
        selector_curve = (
            auto["chain_selector"]
            if direct_selector
            else np.full(total_samples, self.chain_selector, dtype=np.float32)
        )

        # Expand enabled MacroBindings into per-layer and rack-level control curves.
        layer_inst_auto: dict[int, dict[str, np.ndarray]] = {}
        layer_gain_curves: dict[int, np.ndarray] = {}
        layer_pan_curves: dict[int, np.ndarray] = {}
        layer_fx_curves: dict[int, dict[int, dict[str, np.ndarray]]] = {}
        rack_fx_curves: dict[int, dict[str, np.ndarray]] = {}

        for rb in resolved_bindings:
            if not rb.binding.enabled:
                continue
            mapped = rb.binding.map_curve(macro_curves[rb.binding.macro])
            if rb.kind == "chain_selector":
                if not direct_selector:
                    selector_curve = np.clip(mapped, 0.0, 127.0).astype(np.float32)
            elif rb.kind == "rack_fx":
                assert rb.stage_idx is not None and rb.param_name is not None
                rack_fx_curves.setdefault(rb.stage_idx, {})[rb.param_name] = mapped
            elif rb.kind == "layer_gain":
                assert rb.layer_idx is not None
                layer_gain_curves[rb.layer_idx] = mapped
            elif rb.kind == "layer_pan":
                assert rb.layer_idx is not None
                layer_pan_curves[rb.layer_idx] = np.clip(mapped, -1.0, 1.0).astype(
                    np.float32
                )
            elif rb.kind == "layer_fx":
                assert (
                    rb.layer_idx is not None
                    and rb.stage_idx is not None
                    and rb.param_name is not None
                )
                layer_fx_curves.setdefault(rb.layer_idx, {}).setdefault(
                    rb.stage_idx, {}
                )[rb.param_name] = mapped
            elif rb.kind == "layer_param":
                assert rb.layer_idx is not None and rb.param_name is not None
                layer_inst_auto.setdefault(rb.layer_idx, {})[rb.param_name] = mapped

        if not self.layers or not note_list:
            return AudioBuffer.silence(total_samples)

        any_solo = any(layer.solo for layer in self.layers)
        cc_base = list(cc_events) if cc_events else None
        bend_base = list(pitch_bends) if pitch_bends else None
        acc = np.zeros((2, total_samples), dtype=np.float32)

        for idx, layer in enumerate(self.layers):
            if layer.mute or (any_solo and not layer.solo):
                continue

            sel_lo, sel_hi = layer.selector_range
            sf_lo, sf_hi = layer.selector_fade
            sel_gain_curve = _zone_gain_array(
                selector_curve, float(sel_lo), float(sel_hi), sf_lo, sf_hi
            )
            if float(np.max(sel_gain_curve)) <= 0.0:
                continue

            k_lo, k_hi = layer.key_range
            kf_lo, kf_hi = layer.key_fade
            v_lo, v_hi = layer.velocity_range
            vf_lo, vf_hi = layer.velocity_fade

            # Filter notes by key/velocity zones and active selector window.
            grouped: dict[float, list[NoteEvent]] = {}
            for note in note_list:
                g_key = _zone_gain(
                    float(note.pitch), float(k_lo), float(k_hi), kf_lo, kf_hi
                )
                if g_key <= 0.0:
                    continue
                g_vel = _zone_gain(
                    float(note.velocity), float(v_lo), float(v_hi), vf_lo, vf_hi
                )
                note_gain = g_key * g_vel
                if note_gain <= 0.0:
                    continue
                s_start = tl.beats_to_samples(note.start_beat)
                if s_start >= total_samples:
                    continue
                s_end = min(
                    total_samples, s_start + max(1, tl.note_duration_samples(note))
                )
                if not np.any(sel_gain_curve[s_start:s_end] > 0.0):
                    continue
                gain_key = round(note_gain, 4)
                grouped.setdefault(gain_key, []).append(note.model_copy(deep=True))

            if not grouped:
                continue

            layer_data = np.zeros((2, total_samples), dtype=np.float32)
            inst_auto = layer_inst_auto.get(idx)

            for gain_val in sorted(grouped.keys()):
                group_notes = grouped[gain_val]
                group_cc = (
                    [c.model_copy(deep=True) for c in cc_base] if cc_base else None
                )
                group_bends = (
                    [b.model_copy(deep=True) for b in bend_base] if bend_base else None
                )
                if layer.midi_fx is not None:
                    group_notes, group_cc, group_bends = layer.midi_fx.process(
                        group_notes,
                        group_cc,
                        group_bends,
                    )
                if not group_notes:
                    continue

                rendered = _render_child_instrument(
                    layer.instrument,
                    group_notes,
                    timeline=tl,
                    duration_seconds=total_sec,
                    cc_events=group_cc,
                    pitch_bends=group_bends,
                    tuning=tuning,
                    param_automation=inst_auto,
                ).pad_or_trim(total_samples)

                if abs(gain_val - 1.0) > 1e-6:
                    layer_data += rendered.data * np.float32(gain_val)
                else:
                    layer_data += rendered.data

            layer_buf = AudioBuffer(layer_data)

            # Per-layer FXChain (with optional macro-modulated FX curves).
            if layer.fx is not None:
                layer_buf = layer.fx.process(
                    layer_buf,
                    param_curves=layer_fx_curves.get(idx) or None,
                    timeline=tl,
                ).pad_or_trim(total_samples)

            out_data = layer_buf.data.copy()

            # Apply continuous chain_selector zone crossfade curve.
            if float(np.min(sel_gain_curve)) < 1.0 - 1e-6:
                out_data *= sel_gain_curve[np.newaxis, :]

            # Apply layer gain_db (static or macro-automated).
            if idx in layer_gain_curves:
                lin = np.power(
                    10.0, layer_gain_curves[idx].astype(np.float64) / 20.0
                ).astype(np.float32)
                out_data *= lin[np.newaxis, :]
            elif abs(layer.gain_db) > 1e-6:
                out_data *= np.float32(10.0 ** (layer.gain_db / 20.0))

            # Apply constant-power stereo pan (static or macro-automated).
            if idx in layer_pan_curves:
                p = np.clip(layer_pan_curves[idx].astype(np.float64), -1.0, 1.0)
                angle = (p + 1.0) * (np.pi * 0.25)
                out_data[0] *= (np.cos(angle) * np.sqrt(2.0)).astype(np.float32)
                out_data[1] *= (np.sin(angle) * np.sqrt(2.0)).astype(np.float32)
            elif abs(layer.pan) > 1e-6:
                pan_angle = (layer.pan + 1.0) * (math.pi * 0.25)
                out_data[0] *= np.float32(math.cos(pan_angle) * math.sqrt(2.0))
                out_data[1] *= np.float32(math.sin(pan_angle) * math.sqrt(2.0))

            acc += out_data

        mix_buf = AudioBuffer(acc)
        if self.fx is not None:
            mix_buf = self.fx.process(
                mix_buf,
                param_curves=rack_fx_curves or None,
                timeline=tl,
            ).pad_or_trim(total_samples)
        return mix_buf

    # ------------------------------------------------------------------ Preset serialization

    def to_preset(
        self,
        name: str | None = None,
        *,
        tags: list[str] | None = None,
    ) -> Preset:
        """Serialize this ``InstrumentRack`` to a lossless JSON-safe ``Preset``."""
        from vibewhl.core.presets import (
            MacroBindingSpec,
            Preset,
            RackLayerSpec,
            _fx_chain_to_specs,
            _midi_fx_chain_to_specs,
            preset_from_instrument,
        )

        self.validate_bindings()
        layer_specs: list[RackLayerSpec] = []
        for layer in self.layers:
            inst_preset = preset_from_instrument(layer.instrument, name=layer.name)
            layer_specs.append(
                RackLayerSpec(
                    name=layer.name,
                    instrument=inst_preset,
                    key_range=layer.key_range,
                    velocity_range=layer.velocity_range,
                    selector_range=layer.selector_range,
                    key_fade=layer.key_fade,
                    velocity_fade=layer.velocity_fade,
                    selector_fade=layer.selector_fade,
                    midi_fx=(
                        _midi_fx_chain_to_specs(layer.midi_fx)
                        if layer.midi_fx is not None
                        else []
                    ),
                    midi_fx_seed=int(layer.midi_fx.seed)
                    if layer.midi_fx is not None
                    else 0,
                    effects=_fx_chain_to_specs(layer.fx)
                    if layer.fx is not None
                    else [],
                    gain_db=layer.gain_db,
                    pan=layer.pan,
                    mute=layer.mute,
                    solo=layer.solo,
                )
            )

        binding_specs = [
            MacroBindingSpec(
                macro=b.macro,
                target=b.target,
                layer=b.layer,
                min_value=b.min_value,
                max_value=b.max_value,
                curve=b.curve,
                enabled=b.enabled,
            )
            for b in self.macro_bindings
        ]

        return Preset(
            name=name or self.name,
            kind="instrument_rack",
            tags=list(tags or []),
            effects=_fx_chain_to_specs(self.fx) if self.fx is not None else [],
            layers=layer_specs,
            macros=dict(self.macros),
            macro_bindings=binding_specs,
            chain_selector=self.chain_selector,
        )

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        allow_custom_dsp: bool = False,
        allow_external_paths: bool = False,
        allowed_root: str | Any | None = None,
    ) -> InstrumentRack:
        """Reconstruct an ``InstrumentRack`` from a ``kind='instrument_rack'`` ``Preset``."""
        from vibewhl.core.presets import (
            _build_chain_from_specs,
            _build_midi_fx_chain_from_specs,
            build_instrument_from_preset,
        )

        if preset.kind != "instrument_rack":
            raise ValueError(
                f"InstrumentRack.from_preset() requires kind='instrument_rack', got '{preset.kind}'"
            )

        layers: list[RackLayer] = []
        for lspec in preset.layers:
            child_inst = build_instrument_from_preset(
                lspec.instrument,
                allow_custom_dsp=allow_custom_dsp,
                allow_external_paths=allow_external_paths,
                allowed_root=allowed_root,
            )
            layer_midi_fx = (
                _build_midi_fx_chain_from_specs(
                    lspec.midi_fx, preset.name, seed=lspec.midi_fx_seed
                )
                if lspec.midi_fx
                else None
            )
            layer_fx = (
                _build_chain_from_specs(lspec.effects, preset.name)
                if lspec.effects
                else None
            )
            layers.append(
                RackLayer(
                    instrument=child_inst,
                    name=lspec.name,
                    key_range=lspec.key_range,
                    velocity_range=lspec.velocity_range,
                    selector_range=lspec.selector_range,
                    key_fade=lspec.key_fade,
                    velocity_fade=lspec.velocity_fade,
                    selector_fade=lspec.selector_fade,
                    midi_fx=layer_midi_fx,
                    fx=layer_fx,
                    gain_db=lspec.gain_db,
                    pan=lspec.pan,
                    mute=lspec.mute,
                    solo=lspec.solo,
                )
            )

        rack_fx = (
            _build_chain_from_specs(preset.effects, preset.name)
            if preset.effects
            else None
        )
        bindings = [
            MacroBinding(
                macro=bspec.macro,
                target=bspec.target,
                min_value=bspec.min_value,
                max_value=bspec.max_value,
                curve=bspec.curve,
                layer=bspec.layer,
                enabled=bspec.enabled,
            )
            for bspec in preset.macro_bindings
        ]
        macros_map: dict[str | int, float] | None = (
            {k: v for k, v in preset.macros.items()} if preset.macros else None
        )
        return cls(
            layers=layers,
            name=preset.name,
            fx=rack_fx,
            macros=macros_map,
            macro_bindings=bindings,
            chain_selector=preset.chain_selector,
        )
