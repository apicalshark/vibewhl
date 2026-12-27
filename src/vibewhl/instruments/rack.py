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
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.core._asset_resolver import (
    AssetProviderProtocol,
    AssetReference,
    iter_fx_assets,
)
from vibewhl.core._rack_primitives import (
    _MACRO_NAME_SET,
    MACRO_NAMES,
    MacroBinding,
    _normalize_fade_margin,
    _normalize_macro_name,
    _normalize_midi_range,
    _split_fx_target,
    _zone_gain,
    _zone_gain_array,
)
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import ParameterValidationError, TypeValidationError
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.midi_fx_rack import MidiFXRack
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments.protocol import (
    ExpressiveInstrumentMixin,
    InstrumentProtocol,
    ParameterSpec,
)

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset
    from vibewhl.fx.chain import FXChain

__all_primitives__ = (
    MACRO_NAMES,
    _MACRO_NAME_SET,
    MacroBinding,
    _normalize_macro_name,
    _normalize_midi_range,
    _normalize_fade_margin,
    _zone_gain,
    _zone_gain_array,
    _split_fx_target,
)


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
    midi_fx: MidiFXChain | MidiFXRack | None = None
    fx: FXChain | None = None
    gain_db: float = 0.0
    pan: float = 0.0
    mute: bool = False
    solo: bool = False
    output_bus: str | None = None
    sends: dict[str, float] = field(default_factory=dict)

    def uses_dawdreamer(self, _seen: set[int] | None = None) -> bool:
        """Return True if this layer's instrument or FX invokes DawDreamer/Faust."""
        from vibewhl.core.faust_util import object_uses_dawdreamer

        seen = set() if _seen is None else _seen
        seen.add(id(self))
        return object_uses_dawdreamer(self.instrument, seen) or object_uses_dawdreamer(
            self.fx, seen
        )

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
            midi_fx: MidiFXChain | MidiFXRack | None = None,
            fx: Any | None = None,
            gain_db: float = 0.0,
            pan: float = 0.0,
            mute: bool = False,
            solo: bool = False,
            output_bus: str | None = None,
            sends: Mapping[str, float] | None = None,
        ) -> None: ...

    def __post_init__(self) -> None:
        if not isinstance(self.instrument, InstrumentProtocol):
            raise TypeValidationError(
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
        if self.midi_fx is not None and not isinstance(
            self.midi_fx, (MidiFXChain, MidiFXRack)
        ):
            raise TypeValidationError(
                f"RackLayer.midi_fx must be a MidiFXChain, MidiFXRack, or None, got {type(self.midi_fx).__name__}"
            )
        if self.fx is not None:
            from vibewhl.fx.chain import FXChain
            from vibewhl.fx.effect_rack import AudioEffectRack

            if isinstance(self.fx, AudioEffectRack):
                self.fx = FXChain().effect_rack(self.fx)
            elif not isinstance(self.fx, FXChain):
                raise TypeValidationError(
                    f"RackLayer.fx must be an FXChain, AudioEffectRack, or None, got {type(self.fx).__name__}"
                )
        self.gain_db = float(self.gain_db)
        if not math.isfinite(self.gain_db):
            raise ParameterValidationError(
                f"RackLayer.gain_db must be finite, got {self.gain_db}"
            )
        self.pan = float(self.pan)
        if not math.isfinite(self.pan) or not (-1.0 <= self.pan <= 1.0):
            raise ParameterValidationError(
                f"RackLayer.pan must be in [-1.0, 1.0], got {self.pan}"
            )
        self.mute = bool(self.mute)
        self.solo = bool(self.solo)
        self.output_bus = (
            str(self.output_bus).strip()
            if self.output_bus is not None and str(self.output_bus).strip()
            else None
        )
        self.sends = (
            {str(k): float(v) for k, v in self.sends.items()} if self.sends else {}
        )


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
    aftertouch_events: Sequence[Any] | None = None,
    polytouch_events: Sequence[Any] | None = None,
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
    eff_notes = notes
    unhandled_at: Sequence[Any] | None = None
    unhandled_poly: Sequence[Any] | None = None
    if aftertouch_events:
        if "aftertouch_events" in params or accepts_any:
            kwargs["aftertouch_events"] = list(aftertouch_events)
        else:
            unhandled_at = aftertouch_events
    if polytouch_events:
        if "polytouch_events" in params or accepts_any:
            kwargs["polytouch_events"] = list(polytouch_events)
        else:
            unhandled_poly = polytouch_events
    if unhandled_at or unhandled_poly:
        from vibewhl.core.playlist import project_aftertouch_to_notes

        eff_notes = project_aftertouch_to_notes(
            eff_notes,
            aftertouch_events=unhandled_at,
            polytouch_events=unhandled_poly,
        )
    if tuning is not None and ("tuning" in params or accepts_any):
        kwargs["tuning"] = tuning
    if param_automation and ("param_automation" in params or accepts_any):
        kwargs["param_automation"] = dict(param_automation)

    buf = render_fn(eff_notes, **kwargs)
    if not isinstance(buf, AudioBuffer):
        raise TypeValidationError(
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
                raise TypeValidationError(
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
        self.modulators: dict[str, Any] = {}
        self.mod_routes: list[dict[str, Any]] = []

        if layers:
            for item in layers:
                self.add_layer(item)
        if macro_bindings:
            for binding in macro_bindings:
                self.add_macro_binding(binding)

    def uses_dawdreamer(self, _seen: set[int] | None = None) -> bool:
        """Return True if any layer instrument/FX or rack FX invokes DawDreamer/Faust."""
        from vibewhl.core.faust_util import object_uses_dawdreamer

        seen = set() if _seen is None else _seen
        seen.add(id(self))
        if object_uses_dawdreamer(self.fx, seen):
            return True
        return any(layer.uses_dawdreamer(seen) for layer in self.layers)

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
                    "output_bus": layer.output_bus,
                    "sends": dict(layer.sends),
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
        output_bus: str | None = None,
        sends: Mapping[str, float] | None = None,
    ) -> RackLayer:
        """Append a :class:`RackLayer` (or wrap an ``InstrumentProtocol`` engine) to this rack."""
        if isinstance(layer_or_instrument, RackLayer):
            layer = layer_or_instrument
            if name is not None:
                layer.name = str(name).strip()
            if output_bus is not None:
                layer.output_bus = str(output_bus).strip() or None
            if sends is not None:
                layer.sends = {str(k): float(v) for k, v in sends.items()}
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
                output_bus=output_bus,
                sends=dict(sends) if sends is not None else {},
            )
        else:
            raise TypeValidationError(
                "add_layer() expects a RackLayer or InstrumentProtocol, "
                f"got {type(layer_or_instrument).__name__}"
            )
        if not layer.name:
            layer.name = self._next_auto_layer_name()
        if any(existing.name == layer.name for existing in self.layers):
            raise ParameterValidationError(
                f"InstrumentRack '{self.name}' already has a layer named '{layer.name}'"
            )
        self.layers.append(layer)
        return layer

    def _resolve_layer_index(self, key: int | str) -> int:
        if isinstance(key, bool):
            raise TypeValidationError(f"Invalid layer identifier {key!r}")
        if isinstance(key, (int, np.integer)):
            idx = int(key)
            if idx < 0:
                idx += len(self.layers)
            if not (0 <= idx < len(self.layers)):
                raise ParameterValidationError(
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
        raise ParameterValidationError(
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
            raise ParameterValidationError(
                f"Macro '{slot}' value must be finite, got {value!r}"
            )
        self.macros[slot] = float(np.clip(v, 0.0, 1.0))
        return self

    def set_chain_selector(self, value: float) -> InstrumentRack:
        """Set the rack ``chain_selector`` position (clamped to ``0.0..127.0``)."""
        v = float(value)
        if not math.isfinite(v):
            raise ParameterValidationError(
                f"chain_selector must be finite, got {value!r}"
            )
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
            raise ParameterValidationError(
                f"MacroBinding target '{stage_spec}:{param_spec}' requires an FXChain "
                f"with stages on {owner_label}, but none is configured"
            )
        try:
            stage_idx = chain._resolve_stage_index(stage_spec)
        except (IndexError, KeyError, ValueError) as exc:
            avail_stages = ", ".join(
                f"{i}:{st.name}" for i, st in enumerate(chain.stages)
            )
            raise ParameterValidationError(
                f"MacroBinding FX stage '{stage_spec}' not found on {owner_label}. "
                f"Available stages: {avail_stages}"
            ) from exc
        slot = chain.stages[stage_idx]
        canon = slot.param_name(param_spec)
        try:
            slot.get_param(canon)
        except (KeyError, TypeError, ValueError) as exc:
            avail_params = ", ".join(sorted(slot.params)) or "(none)"
            raise ParameterValidationError(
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
                    raise ParameterValidationError(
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
            raise ParameterValidationError(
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
            raise ParameterValidationError(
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
            raise ParameterValidationError(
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
            raise TypeValidationError(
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

    def add_modulator(self, name: str, modulator: Any) -> InstrumentRack:
        """Attach a device-scoped modulator slot to this InstrumentRack."""
        key = str(name).strip()
        if not key:
            from vibewhl.core.errors import ParameterValidationError

            raise ParameterValidationError("Modulator name must be non-empty")
        self.modulators[key] = modulator
        return self

    def route_modulator(
        self,
        source: str,
        target: str,
        *,
        amount: float = 1.0,
        offset: float = 0.0,
        enabled: bool = True,
    ) -> InstrumentRack:
        """Route a device-scoped modulator to a rack macro or chain_selector."""
        src = str(source).strip()
        if src not in self.modulators:
            from vibewhl.core.errors import LookupValidationError

            raise LookupValidationError(
                f"Unknown rack modulator '{src}'. Call add_modulator() first."
            )
        self.mod_routes.append(
            {
                "source": src,
                "target": str(target).strip(),
                "amount": float(amount),
                "offset": float(offset),
                "enabled": bool(enabled),
            }
        )
        return self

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

    def _render_internal(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
        collect_stems: bool = False,
        default_bus: str = "master",
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        aftertouch_events: Sequence[Any] | None = None,
        polytouch_events: Sequence[Any] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> dict[str, AudioBuffer]:
        """Render active rack layers into a single mix or per-bus stereo stems."""
        from vibewhl.instruments.protocol import max_sustain_end_seconds

        tl = timeline or Timeline(bpm=120.0)
        note_list = list(notes)
        cc_base = list(cc_events) if cc_events else None
        bend_base = list(pitch_bends) if pitch_bends else None
        key = default_bus if collect_stems else "mix"

        any_solo = any(layer.solo for layer in self.layers)
        active_layers: list[tuple[int, RackLayer]] = [
            (idx, layer)
            for idx, layer in enumerate(self.layers)
            if not layer.mute and (not any_solo or layer.solo)
        ]

        # Phase 1: Upfront MIDI preparation pass (zone grouping + single-pass layer midi_fx).
        # Do not early-return on empty note_list when any active layer has generative midi_fx.
        prepared_layers: dict[
            int,
            list[
                tuple[
                    float,
                    list[NoteEvent],
                    list[CCEvent] | None,
                    list[PitchBendEvent] | None,
                ]
            ],
        ] = {}
        all_post_notes: list[NoteEvent] = []
        max_post_end_s = 0.0

        for idx, layer in active_layers:
            k_lo, k_hi = layer.key_range
            kf_lo, kf_hi = layer.key_fade
            v_lo, v_hi = layer.velocity_range
            vf_lo, vf_hi = layer.velocity_fade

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
                gain_key = round(note_gain, 4)
                grouped.setdefault(gain_key, []).append(note.model_copy(deep=True))

            if not grouped:
                if layer.midi_fx is not None:
                    grouped[1.0] = []
                else:
                    continue

            layer_groups: list[
                tuple[
                    float,
                    list[NoteEvent],
                    list[CCEvent] | None,
                    list[PitchBendEvent] | None,
                ]
            ] = []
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
                layer_groups.append((gain_val, group_notes, group_cc, group_bends))
                all_post_notes.extend(group_notes)
                group_end_s = max_sustain_end_seconds(group_notes, group_cc, tl)
                max_post_end_s = max(max_post_end_s, group_end_s)
            if layer_groups:
                prepared_layers[idx] = layer_groups

        # Phase 2: Resolve final render duration from explicit args or post-midi_fx notes.
        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(float(duration_beats)) + float(tail_seconds)
        elif all_post_notes:
            total_sec = max_post_end_s + max(0.5, float(tail_seconds))
        elif note_list:
            max_end_s = max_sustain_end_seconds(note_list, cc_events, tl)
            total_sec = max_end_s + max(0.5, float(tail_seconds))
        else:
            return {key: AudioBuffer.silence(0)}

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0:
            return {key: AudioBuffer.silence(0)}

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

        # Evaluate device-scoped rack modulators targeting macros or chain_selector.
        if self.modulators and self.mod_routes:
            from vibewhl.core.modulation import evaluate_modulator

            mod_notes = all_post_notes if all_post_notes else note_list
            mod_cache: dict[str, np.ndarray] = {}
            for route in self.mod_routes:
                if not route.get("enabled", True):
                    continue
                src_name = str(route["source"])
                if src_name not in self.modulators:
                    continue
                if src_name not in mod_cache:
                    mod_cache[src_name] = evaluate_modulator(
                        self.modulators[src_name], tl, total_samples, notes=mod_notes
                    )
                sig = mod_cache[src_name].astype(np.float64) * float(
                    route.get("amount", 1.0)
                ) + float(route.get("offset", 0.0))
                tgt = str(route["target"])
                if tgt in macro_curves:
                    macro_curves[tgt] = np.clip(
                        macro_curves[tgt].astype(np.float64) + sig, 0.0, 1.0
                    ).astype(np.float32)
                elif tgt == "chain_selector":
                    selector_curve = np.clip(
                        selector_curve.astype(np.float64) + sig, 0.0, 127.0
                    ).astype(np.float32)
                    direct_selector = True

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

        if not self.layers or not prepared_layers:
            return {key: AudioBuffer.silence(total_samples)}

        stem_accums: dict[str, np.ndarray] = {}

        def _get_stem(bus_key: str) -> np.ndarray:
            arr = stem_accums.get(bus_key)
            if arr is None:
                arr = np.zeros((2, total_samples), dtype=np.float32)
                stem_accums[bus_key] = arr
            return arr

        for idx, layer in active_layers:
            synth_groups = prepared_layers.get(idx)
            if not synth_groups:
                continue

            sel_lo, sel_hi = layer.selector_range
            sf_lo, sf_hi = layer.selector_fade
            sel_gain_curve = _zone_gain_array(
                selector_curve, float(sel_lo), float(sel_hi), sf_lo, sf_hi
            )
            if float(np.max(sel_gain_curve)) <= 0.0:
                continue

            layer_data = np.zeros((2, total_samples), dtype=np.float32)
            inst_auto = layer_inst_auto.get(idx)
            rendered_any = False

            for gain_val, group_notes, group_cc, group_bends in synth_groups:
                active_notes: list[NoteEvent] = []
                for note in group_notes:
                    s_start = tl.beats_to_samples(note.start_beat)
                    if s_start >= total_samples:
                        continue
                    s_end = min(
                        total_samples, s_start + max(1, tl.note_duration_samples(note))
                    )
                    if not np.any(sel_gain_curve[s_start:s_end] > 0.0):
                        continue
                    active_notes.append(note)
                if not active_notes:
                    continue

                rendered_any = True
                rendered = _render_child_instrument(
                    layer.instrument,
                    active_notes,
                    timeline=tl,
                    duration_seconds=total_sec,
                    cc_events=group_cc,
                    pitch_bends=group_bends,
                    aftertouch_events=aftertouch_events,
                    polytouch_events=polytouch_events,
                    tuning=tuning,
                    param_automation=inst_auto,
                ).pad_or_trim(total_samples)

                if abs(gain_val - 1.0) > 1e-6:
                    layer_data += rendered.data * np.float32(gain_val)
                else:
                    layer_data += rendered.data

            if not rendered_any:
                continue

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

            target_key = (
                (layer.output_bus if layer.output_bus is not None else default_bus)
                if collect_stems
                else "mix"
            )
            _get_stem(target_key)[:] += out_data

        if not stem_accums:
            key = default_bus if collect_stems else "mix"
            stem_accums[key] = np.zeros((2, total_samples), dtype=np.float32)

        out_stems: dict[str, AudioBuffer] = {}
        fx_key = default_bus if collect_stems else "mix"
        for bus_key, arr in stem_accums.items():
            buf = AudioBuffer(arr)
            if self.fx is not None and bus_key == fx_key:
                buf = self.fx.process(
                    buf,
                    param_curves=rack_fx_curves or None,
                    timeline=tl,
                ).pad_or_trim(total_samples)
            out_stems[bus_key] = buf
        return out_stems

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
        aftertouch_events: Sequence[Any] | None = None,
        polytouch_events: Sequence[Any] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer:
        """Render all active rack layers in parallel, applying zones, FX, and macros."""
        return self._render_internal(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            collect_stems=False,
            cc_events=cc_events,
            pitch_bends=pitch_bends,
            aftertouch_events=aftertouch_events,
            polytouch_events=polytouch_events,
            tuning=tuning,
            param_automation=param_automation,
        )["mix"]

    def render_stems(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
        default_bus: str = "master",
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        aftertouch_events: Sequence[Any] | None = None,
        polytouch_events: Sequence[Any] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> dict[str, AudioBuffer]:
        """Render rack layers grouped by ``layer.output_bus`` (fallback ``default_bus``)."""
        return self._render_internal(
            notes,
            timeline=timeline,
            duration_beats=duration_beats,
            duration_seconds=duration_seconds,
            tail_seconds=tail_seconds,
            collect_stems=True,
            default_bus=default_bus,
            cc_events=cc_events,
            pitch_bends=pitch_bends,
            aftertouch_events=aftertouch_events,
            polytouch_events=polytouch_events,
            tuning=tuning,
            param_automation=param_automation,
        )

    def multiout_targets(self) -> tuple[str, ...]:
        """Return sorted unique explicit ``output_bus`` names configured on rack layers."""
        return tuple(
            sorted(
                {
                    str(layer.output_bus)
                    for layer in self.layers
                    if layer.output_bus is not None
                }
            )
        )

    def multiout_sends(self) -> dict[str, dict[str, float]]:
        """Return per-output-bus aux send declarations aggregated from rack layers."""
        out: dict[str, dict[str, float]] = {}
        for layer in self.layers:
            if not layer.sends:
                continue
            bus_key = (
                str(layer.output_bus) if layer.output_bus is not None else "master"
            )
            slot = out.setdefault(bus_key, {})
            for target_bus, gain_db in layer.sends.items():
                slot[str(target_bus)] = float(gain_db)
        return out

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
            _midi_fx_chain_to_specs,
            preset_from_instrument,
        )
        from vibewhl.fx.presets import fx_chain_to_specs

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
                        if isinstance(layer.midi_fx, MidiFXChain)
                        else []
                    ),
                    midi_fx_seed=int(layer.midi_fx.seed)
                    if isinstance(layer.midi_fx, MidiFXChain)
                    else 0,
                    midi_fx_rack=(
                        layer.midi_fx.to_preset(name=f"{layer.name}_midi_fx_rack")
                        if isinstance(layer.midi_fx, MidiFXRack)
                        else None
                    ),
                    effects=fx_chain_to_specs(layer.fx) if layer.fx is not None else [],
                    gain_db=layer.gain_db,
                    pan=layer.pan,
                    mute=layer.mute,
                    solo=layer.solo,
                    output_bus=layer.output_bus,
                    sends=dict(layer.sends),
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

        from vibewhl.core.modulation import serialize_modulator

        serialized_mods: dict[str, dict[str, Any]] = {}
        for m_name, m_obj in self.modulators.items():
            serialized_mods[m_name] = serialize_modulator(m_obj)

        return Preset(
            name=name or self.name,
            kind="instrument_rack",
            tags=list(tags or []),
            effects=fx_chain_to_specs(self.fx) if self.fx is not None else [],
            layers=layer_specs,
            macros=dict(self.macros),
            macro_bindings=binding_specs,
            chain_selector=self.chain_selector,
            modulators=serialized_mods,
            mod_routes=[dict(r) for r in self.mod_routes],
        )

    @classmethod
    def from_preset(
        cls,
        preset: Preset,
        *,
        allow_custom_dsp: bool = False,
        allow_external_paths: bool = False,
        allowed_root: str | Any | None = None,
        allow_ffmpeg: bool = False,
    ) -> InstrumentRack:
        """Reconstruct an ``InstrumentRack`` from a ``kind='instrument_rack'`` ``Preset``."""
        from vibewhl.core._hooks import get_build_instrument_from_preset_handler
        from vibewhl.core.presets import Preset, _build_midi_fx_chain_from_specs
        from vibewhl.fx.presets import build_fx_chain_from_preset

        build_instrument_from_preset = get_build_instrument_from_preset_handler()

        if preset.kind != "instrument_rack":
            raise ParameterValidationError(
                f"InstrumentRack.from_preset() requires kind='instrument_rack', got '{preset.kind}'"
            )

        layers: list[RackLayer] = []
        for lspec in preset.layers:
            child_inst = build_instrument_from_preset(
                lspec.instrument,
                allow_custom_dsp=allow_custom_dsp,
                allow_external_paths=allow_external_paths,
                allowed_root=allowed_root,
                allow_ffmpeg=allow_ffmpeg,
            )
            layer_midi_fx: MidiFXChain | MidiFXRack | None
            if lspec.midi_fx_rack is not None:
                layer_midi_fx = MidiFXRack.from_preset(lspec.midi_fx_rack)
            elif lspec.midi_fx:
                layer_midi_fx = _build_midi_fx_chain_from_specs(
                    lspec.midi_fx, preset.name, seed=lspec.midi_fx_seed
                )
            else:
                layer_midi_fx = None
            layer_fx = (
                build_fx_chain_from_preset(
                    Preset(name=preset.name, kind="fx_chain", effects=lspec.effects)
                )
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
                    output_bus=lspec.output_bus,
                    sends=dict(lspec.sends),
                )
            )

        rack_fx = (
            build_fx_chain_from_preset(
                Preset(name=preset.name, kind="fx_chain", effects=preset.effects)
            )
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
        rack = cls(
            layers=layers,
            name=preset.name,
            fx=rack_fx,
            macros=macros_map,
            macro_bindings=bindings,
            chain_selector=preset.chain_selector,
        )
        if preset.modulators:
            from vibewhl.core.modulation import deserialize_modulator

            for m_name, m_data in preset.modulators.items():
                rack.add_modulator(m_name, deserialize_modulator(m_data))
        for r in preset.mod_routes:
            if r.get("source") in rack.modulators:
                rack.route_modulator(
                    str(r["source"]),
                    str(r["target"]),
                    amount=float(r.get("amount", 1.0)),
                    offset=float(r.get("offset", 0.0)),
                    enabled=bool(r.get("enabled", True)),
                )
        return rack

    def iter_assets(self) -> Iterator[AssetReference]:
        """Yield external assets referenced by child layer instruments, layer FX, and rack FX."""
        rack_label = f"InstrumentRack:{self.name}" if self.name else "InstrumentRack"
        for idx, layer in enumerate(self.layers):
            layer_label = f"{rack_label}.{layer.name or f'layer_{idx}'}"
            if isinstance(layer.instrument, AssetProviderProtocol):
                yield from layer.instrument.iter_assets()
            yield from iter_fx_assets(layer.fx, surface_prefix=layer_label)
        yield from iter_fx_assets(self.fx, surface_prefix=f"{rack_label}.fx")
