"""Parallel multi-chain AudioEffectRack with 8 macros and chain selector."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from vibewhl.core._asset_resolver import AssetReference, iter_fx_assets
from vibewhl.core._rack_primitives import (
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
from vibewhl.core.errors import LookupValidationError, ParameterValidationError
from vibewhl.core.validation import ValidationIssue
from vibewhl.fx.modular import (
    _estimate_branch_latency_samples,
    _inspect_branch,
    _pad_min_length,
    _run_branch,
    _validate_branch,
    _validate_branch_issues,
    _validate_finite_float,
    _validate_mix,
)

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset
    from vibewhl.core.timeline import Timeline
    from vibewhl.fx.chain import FXChain


def _apply_gain_pan_stereo(
    data: np.ndarray,
    gain_db: float | np.ndarray,
    pan: float | np.ndarray,
) -> np.ndarray:
    """Apply linear gain (from dB) and constant-power stereo pan to (2, N) float64 audio."""
    if isinstance(gain_db, np.ndarray):
        lin = np.power(10.0, gain_db.astype(np.float64) / 20.0)
    else:
        lin = 10.0 ** (float(gain_db) / 20.0)
    if isinstance(pan, np.ndarray):
        p = np.clip(pan.astype(np.float64), -1.0, 1.0)
        angle = (p + 1.0) * (np.pi * 0.25)
        gl = np.cos(angle) * np.sqrt(2.0)
        gr = np.sin(angle) * np.sqrt(2.0)
        out = np.empty_like(data, dtype=np.float64)
        out[0] = data[0] * lin * gl
        out[1] = data[1] * lin * gr
        return out
    p_f = float(np.clip(float(pan), -1.0, 1.0))
    if abs(p_f) < 1e-9:
        return data * lin
    angle_f = (p_f + 1.0) * (math.pi * 0.25)
    gl_f = math.cos(angle_f) * math.sqrt(2.0)
    gr_f = math.sin(angle_f) * math.sqrt(2.0)
    out = np.empty_like(data, dtype=np.float64)
    out[0] = data[0] * (lin * gl_f)
    out[1] = data[1] * (lin * gr_f)
    return out


def _serialize_fx_chain_or_none(branch: Any, *, label: str) -> dict[str, Any] | None:
    from vibewhl.fx._preset_hooks import _serialize_fx_branch_to_preset_dict

    return _serialize_fx_branch_to_preset_dict(branch, label=label)


def _deserialize_fx_chain_or_none(data: Any) -> Any:
    from vibewhl.fx._preset_hooks import _deserialize_fx_branch_from_preset_dict

    return _deserialize_fx_branch_from_preset_dict(data)


@dataclass
class EffectChain:
    """Single parallel chain inside an :class:`AudioEffectRack`."""

    name: str
    fx: FXChain | Callable[[AudioBuffer], AudioBuffer] | None = None
    selector_range: tuple[int, int] = (0, 127)
    selector_fade: float | tuple[float, float] = 0.0
    gain_db: float = 0.0
    pan: float = 0.0
    mute: bool = False
    solo: bool = False

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ParameterValidationError(
                "EffectChain.name must be a non-empty string"
            )
        self.fx = _validate_branch(self.fx)
        self.selector_range = _normalize_midi_range(
            self.selector_range, "selector_range"
        )
        self.selector_fade = _normalize_fade_margin(self.selector_fade, "selector_fade")
        self.gain_db = _validate_finite_float("gain_db", self.gain_db)
        pan_val = _validate_finite_float("pan", self.pan)
        if not (-1.0 <= pan_val <= 1.0):
            raise ParameterValidationError(
                f"EffectChain.pan must be in [-1.0, 1.0], got {self.pan}"
            )
        self.pan = pan_val
        self.mute = bool(self.mute)
        self.solo = bool(self.solo)

    def uses_dawdreamer(self, _seen: set[int] | None = None) -> bool:
        """Return True if this chain's FX invokes DawDreamer/Faust."""
        from vibewhl.core.faust_util import object_uses_dawdreamer

        seen = set() if _seen is None else _seen
        seen.add(id(self))
        return object_uses_dawdreamer(self.fx, seen)

    def freeze_payload(self) -> dict[str, Any]:
        """Return deterministic state for track freeze fingerprinting."""
        return {
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "name": self.name,
            "fx": self.fx,
            "selector_range": list(self.selector_range),
            "selector_fade": (
                list(self.selector_fade)
                if isinstance(self.selector_fade, tuple)
                else float(self.selector_fade)
            ),
            "gain_db": float(self.gain_db),
            "pan": float(self.pan),
            "mute": bool(self.mute),
            "solo": bool(self.solo),
        }


@runtime_checkable
class ContainerStageProtocol(Protocol):
    """Unified protocol for stateful FX container stages (e.g. AudioEffectRack)."""

    _is_fx_container_stage: bool

    def process(self, buf: AudioBuffer) -> AudioBuffer: ...

    def clone(self) -> Any: ...

    def validate(self, *, location: str = ...) -> list[ValidationIssue]: ...

    def inspect(self) -> dict[str, Any]: ...

    def to_preset(
        self, name: str = ..., *, tags: list[str] | None = None
    ) -> Preset: ...


def normalize_fx_chain(fx: Any) -> FXChain | None:
    """Wrap a bare :class:`AudioEffectRack` in an ``FXChain``; pass ``FXChain``/``None`` through."""
    if fx is None:
        return None
    if getattr(fx, "_is_audio_effect_rack", False) or isinstance(fx, AudioEffectRack):
        from vibewhl.fx._preset_hooks import _wrap_effect_rack_in_chain

        return _wrap_effect_rack_in_chain(fx)
    return fx


class AudioEffectRack:
    """Parallel multi-chain FX container with 8 automatable macros and chain selector.

    Supports:
    - Arbitrary parallel :class:`EffectChain` branches with ``selector_range``/``selector_fade``
      equal-power zone crossfades, ``gain_db``, constant-power ``pan``, ``mute``, and ``solo``
    - 8 normalized macro slots (``macro_1``..``macro_8`` in ``0.0..1.0``) + ``chain_selector`` (``0..127``)
    - Declarative :class:`MacroBinding` routes driving ``chain_selector``,
      ``<chain>.gain_db``, ``<chain>.pan``, ``<chain>.fx:<stage>:<param>``,
      and rack ``post_fx`` via ``fx:<stage>:<param>``
    - Optional rack-level ``post_fx`` ``FXChain``
    - Lossless JSON ``Preset`` serialization (``kind="audio_effect_rack"``)
    """

    _is_audio_effect_rack: bool = True
    _is_fx_container_stage: bool = True
    _accepts_fx_context: bool = True

    def __init__(
        self,
        chains: Sequence[EffectChain] = (),
        *,
        post_fx: FXChain | Callable[[AudioBuffer], AudioBuffer] | None = None,
        macros: Mapping[str, float] | None = None,
        macro_bindings: Sequence[MacroBinding] = (),
        chain_selector: float = 0.0,
        enabled: bool = True,
        mix: float = 1.0,
    ) -> None:
        self._chains: list[EffectChain] = []
        for ch in chains:
            self.add_chain(ch)
        self._post_fx: Any = _validate_branch(post_fx)
        self._macros: dict[str, float] = {m: 0.0 for m in MACRO_NAMES}
        if macros:
            for k, v in macros.items():
                self.set_macro(k, v)
        self._macro_bindings: list[MacroBinding] = list(macro_bindings)
        self._chain_selector: float = 0.0
        self.chain_selector = chain_selector
        self._enabled: bool = bool(enabled)
        self._mix: float = _validate_mix(mix)
        self._modulators: dict[str, Any] = {}
        self._mod_routes: list[dict[str, Any]] = []

    @property
    def chains(self) -> list[EffectChain]:
        return self._chains

    @property
    def post_fx(self) -> Any:
        return self._post_fx

    @post_fx.setter
    def post_fx(self, value: Any) -> None:
        self._post_fx = _validate_branch(value)

    def uses_dawdreamer(self, _seen: set[int] | None = None) -> bool:
        """Return True if any parallel chain or post_fx invokes DawDreamer/Faust."""
        from vibewhl.core.faust_util import object_uses_dawdreamer

        seen = set() if _seen is None else _seen
        seen.add(id(self))
        if object_uses_dawdreamer(self._post_fx, seen):
            return True
        return any(ch.uses_dawdreamer(seen) for ch in self._chains)

    def freeze_payload(self) -> dict[str, Any]:
        """Return deterministic state for track freeze fingerprinting."""
        return {
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "chains": list(self._chains),
            "post_fx": self._post_fx,
            "macros": dict(self._macros),
            "macro_bindings": list(self._macro_bindings),
            "chain_selector": float(self._chain_selector),
            "enabled": bool(self._enabled),
            "mix": float(self._mix),
            "modulators": dict(self._modulators),
            "mod_routes": list(self._mod_routes),
        }

    @property
    def macros(self) -> dict[str, float]:
        return self._macros

    @property
    def macro_bindings(self) -> list[MacroBinding]:
        return self._macro_bindings

    @property
    def chain_selector(self) -> float:
        return self._chain_selector

    @chain_selector.setter
    def chain_selector(self, value: float) -> None:
        val = _validate_finite_float("chain_selector", value)
        self._chain_selector = float(np.clip(val, 0.0, 127.0))

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = bool(value)

    @property
    def mix(self) -> float:
        return self._mix

    @mix.setter
    def mix(self, value: float) -> None:
        self._mix = _validate_mix(value)

    @property
    def modulators(self) -> dict[str, Any]:
        return self._modulators

    @property
    def mod_routes(self) -> list[dict[str, Any]]:
        return self._mod_routes

    def add_modulator(self, name: str, modulator: Any) -> AudioEffectRack:
        """Attach a device-scoped modulator slot to this AudioEffectRack."""
        key = str(name).strip()
        if not key:
            raise ParameterValidationError("Modulator name must be non-empty")
        self._modulators[key] = modulator
        return self

    def route_modulator(
        self,
        source: str,
        target: str,
        *,
        amount: float = 1.0,
        offset: float = 0.0,
        enabled: bool = True,
    ) -> AudioEffectRack:
        """Route a device-scoped modulator to a rack macro or chain_selector."""
        src = str(source).strip()
        if src not in self._modulators:
            raise LookupValidationError(
                f"Unknown rack modulator '{src}'. Call add_modulator() first."
            )
        self._mod_routes.append(
            {
                "source": src,
                "target": str(target).strip(),
                "amount": float(amount),
                "offset": float(offset),
                "enabled": bool(enabled),
            }
        )
        return self

    def add_chain(
        self,
        chain: EffectChain | str,
        fx: FXChain | Callable[[AudioBuffer], AudioBuffer] | None = None,
        *,
        selector_range: tuple[int, int] = (0, 127),
        selector_fade: float | tuple[float, float] = 0.0,
        gain_db: float = 0.0,
        pan: float = 0.0,
        mute: bool = False,
        solo: bool = False,
    ) -> AudioEffectRack:
        """Append an :class:`EffectChain` (or construct one from arguments)."""
        if isinstance(chain, EffectChain):
            entry = chain
        else:
            entry = EffectChain(
                name=str(chain),
                fx=fx,
                selector_range=selector_range,
                selector_fade=selector_fade,
                gain_db=gain_db,
                pan=pan,
                mute=mute,
                solo=solo,
            )
        if any(existing.name == entry.name for existing in self._chains):
            raise ParameterValidationError(
                f"Duplicate EffectChain name '{entry.name}' in AudioEffectRack"
            )
        self._chains.append(entry)
        return self

    def set_macro(self, macro: str | int, value: float) -> AudioEffectRack:
        """Set one macro slot (``macro_1``..``macro_8``) in ``[0.0, 1.0]``."""
        slot = _normalize_macro_name(macro)
        val = _validate_finite_float(slot, value)
        self._macros[slot] = float(np.clip(val, 0.0, 1.0))
        return self

    def set_chain_selector(self, value: float) -> AudioEffectRack:
        """Set the rack chain selector in ``[0.0, 127.0]``."""
        self.chain_selector = value
        return self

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
    ) -> AudioEffectRack:
        """Bind a macro slot to a chain mixer/FX target, post_fx target, or chain_selector."""
        self._macro_bindings.append(
            MacroBinding(
                macro=macro,
                target=target,
                min_value=min_value,
                max_value=max_value,
                curve=curve,
                layer=layer,
                enabled=enabled,
            )
        )
        return self

    def bypass(self, bypassed: bool = True) -> AudioEffectRack:
        self._enabled = not bool(bypassed)
        return self

    def _resolve_chain_index(self, ref: str | int) -> int | None:
        if isinstance(ref, int) and not isinstance(ref, bool):
            idx = ref if ref >= 0 else ref + len(self._chains)
            return idx if 0 <= idx < len(self._chains) else None
        key = str(ref).strip()
        for idx, ch in enumerate(self._chains):
            if ch.name == key:
                return idx
        if key.isdigit():
            idx = int(key)
            return idx if 0 <= idx < len(self._chains) else None
        return None

    def _parse_binding(
        self, binding: MacroBinding
    ) -> tuple[str, int | None, str | None, str | None]:
        """Parse a binding into ``(kind, chain_idx, stage, param)``.

        Kinds: ``'chain_selector'``, ``'post_fx'``, ``'chain_param'``, ``'chain_fx'``.
        """
        tgt = binding.target.strip()
        if binding.layer is None and tgt.lower() == "chain_selector":
            return ("chain_selector", None, None, None)
        if binding.layer is None and tgt.lower().startswith(("fx:", "fx.")):
            stage, param = _split_fx_target(tgt)
            return ("post_fx", None, stage, param)
        if binding.layer is not None:
            idx = self._resolve_chain_index(binding.layer)
            if idx is None:
                raise LookupValidationError(
                    f"AudioEffectRack has no chain matching layer={binding.layer!r}"
                )
            if tgt.lower().startswith(("fx:", "fx.")):
                stage, param = _split_fx_target(tgt)
                return ("chain_fx", idx, stage, param)
            return ("chain_param", idx, None, tgt)
        # "<chain>.<rest>"
        if "." in tgt:
            head, rest = tgt.split(".", 1)
            idx = self._resolve_chain_index(head)
            if idx is not None:
                if rest.lower().startswith(("fx:", "fx.")):
                    stage, param = _split_fx_target(rest)
                    return ("chain_fx", idx, stage, param)
                return ("chain_param", idx, None, rest.strip())
        raise ParameterValidationError(
            f"Unrecognized AudioEffectRack MacroBinding target {binding.target!r}"
        )

    @property
    def latency_samples(self) -> int:
        """Total reported latency in samples across parallel chains and post_fx."""
        if not self._enabled:
            return 0
        any_solo = any(c.solo for c in self._chains)
        max_chain_lat = 0
        for ch in self._chains:
            if any_solo:
                if not ch.solo or ch.mute:
                    continue
            elif ch.mute:
                continue
            lat = _estimate_branch_latency_samples(ch.fx)
            max_chain_lat = max(max_chain_lat, lat)
        post_lat = _estimate_branch_latency_samples(self._post_fx)
        return max_chain_lat + post_lat

    def _run_fx_with_curves(
        self,
        branch: Any,
        buf: AudioBuffer,
        n: int,
        fx_curves: dict[tuple[str, str], np.ndarray],
        *,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
        sidechain_resolver: Any = None,
    ) -> np.ndarray:
        if branch is None:
            return _pad_min_length(buf.data.astype(np.float64, copy=False), n)
        if fx_curves and hasattr(branch, "process") and hasattr(branch, "get_stage"):
            # Resolve stage identifiers to nested {stage_spec: {param_name: curve}} for FXChain.process
            resolved: dict[int | str, dict[str, np.ndarray]] = {}
            for (stage_spec, param_name), curve in fx_curves.items():
                resolved.setdefault(stage_spec, {})[param_name] = curve
            out = branch.process(
                AudioBuffer(buf.data.copy()),
                param_curves=resolved,
                timeline=timeline,
                sidechain_trigger=sidechain_trigger,
                sidechain_resolver=sidechain_resolver,
            )
            return _pad_min_length(out.data.astype(np.float64, copy=False), n)
        return _run_branch(
            branch,
            buf,
            n,
            timeline=timeline,
            sidechain_trigger=sidechain_trigger,
            sidechain_resolver=sidechain_resolver,
        )

    def process(
        self,
        buf: AudioBuffer,
        *,
        param_curves: Mapping[str, np.ndarray | float] | None = None,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
        sidechain_resolver: Any = None,
    ) -> AudioBuffer:
        """Process stereo audio through active chains, macro bindings, and post_fx."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self._enabled or self._mix <= 0.0:
            return AudioBuffer(buf.data.copy())

        n = buf.num_samples
        dry = buf.data.astype(np.float64)

        # Resolve per-sample or scalar macro values.
        macro_scalars: dict[str, float] = dict(self._macros)
        macro_curves: dict[str, np.ndarray] = {}
        selector_scalar: float = self._chain_selector
        selector_curve: np.ndarray | None = None

        if param_curves:
            for raw_k, raw_v in param_curves.items():
                key = str(raw_k).strip().lower()
                if key in macro_scalars:
                    if isinstance(raw_v, np.ndarray):
                        arr = np.clip(
                            np.asarray(raw_v, dtype=np.float32).reshape(-1), 0.0, 1.0
                        )
                        if arr.size < n:
                            arr = np.pad(arr, (0, n - arr.size), mode="edge")
                        else:
                            arr = arr[:n]
                        if float(np.ptp(arr)) < 1e-9:
                            macro_scalars[key] = float(arr[0])
                        else:
                            macro_curves[key] = arr
                    else:
                        macro_scalars[key] = float(np.clip(float(raw_v), 0.0, 1.0))
                elif key == "chain_selector":
                    if isinstance(raw_v, np.ndarray):
                        arr = np.clip(
                            np.asarray(raw_v, dtype=np.float32).reshape(-1), 0.0, 127.0
                        )
                        if arr.size < n:
                            arr = np.pad(arr, (0, n - arr.size), mode="edge")
                        else:
                            arr = arr[:n]
                        if float(np.ptp(arr)) < 1e-9:
                            selector_scalar = float(arr[0])
                        else:
                            selector_curve = arr
                    else:
                        selector_scalar = float(np.clip(float(raw_v), 0.0, 127.0))

        # Evaluate device-scoped rack modulators targeting macros or chain_selector.
        if self._modulators and self._mod_routes:
            from vibewhl.core.modulation import evaluate_modulator
            from vibewhl.core.timeline import Timeline

            eff_tl = timeline if timeline is not None else Timeline(bpm=120.0)
            mod_cache: dict[str, np.ndarray] = {}
            for route in self._mod_routes:
                if not route.get("enabled", True):
                    continue
                src_name = str(route["source"])
                if src_name not in self._modulators:
                    continue
                if src_name not in mod_cache:
                    mod_cache[src_name] = evaluate_modulator(
                        self._modulators[src_name],
                        eff_tl,
                        n,
                        trigger=sidechain_trigger
                        if sidechain_trigger is not None
                        else buf,
                    )
                sig = mod_cache[src_name].astype(np.float64) * float(
                    route.get("amount", 1.0)
                ) + float(route.get("offset", 0.0))
                tgt = str(route["target"]).strip().lower()
                if tgt in macro_scalars:
                    base = (
                        macro_curves[tgt].astype(np.float64)
                        if tgt in macro_curves
                        else np.full(n, macro_scalars[tgt], dtype=np.float64)
                    )
                    macro_curves[tgt] = np.clip(base + sig, 0.0, 1.0).astype(np.float32)
                elif tgt == "chain_selector":
                    base_sel = (
                        selector_curve.astype(np.float64)
                        if selector_curve is not None
                        else np.full(n, selector_scalar, dtype=np.float64)
                    )
                    selector_curve = np.clip(base_sel + sig, 0.0, 127.0).astype(
                        np.float32
                    )

        # Evaluate active MacroBindings.
        chain_gain_override: dict[int, float | np.ndarray] = {}
        chain_pan_override: dict[int, float | np.ndarray] = {}
        chain_fx_curves: dict[int, dict[tuple[str, str], np.ndarray]] = {}
        post_fx_curves: dict[tuple[str, str], np.ndarray] = {}

        for b in self._macro_bindings:
            if not b.enabled:
                continue
            kind, ch_idx, stage_spec, param_name = self._parse_binding(b)
            is_curve = b.macro in macro_curves
            mapped: float | np.ndarray = (
                b.map_curve(macro_curves[b.macro])
                if is_curve
                else b.map_value(macro_scalars[b.macro])
            )
            if kind == "chain_selector":
                if isinstance(mapped, np.ndarray):
                    selector_curve = np.clip(mapped, 0.0, 127.0).astype(np.float32)
                else:
                    selector_scalar = float(np.clip(mapped, 0.0, 127.0))
            elif (
                kind == "post_fx" and stage_spec is not None and param_name is not None
            ):
                arr = (
                    mapped
                    if isinstance(mapped, np.ndarray)
                    else np.full(n, float(mapped), dtype=np.float32)
                )
                post_fx_curves[(stage_spec, param_name)] = arr
            elif kind == "chain_param" and ch_idx is not None:
                if param_name == "gain_db":
                    chain_gain_override[ch_idx] = mapped
                elif param_name == "pan":
                    chain_pan_override[ch_idx] = mapped
            elif (
                kind == "chain_fx"
                and ch_idx is not None
                and stage_spec is not None
                and param_name is not None
            ):
                arr = (
                    mapped
                    if isinstance(mapped, np.ndarray)
                    else np.full(n, float(mapped), dtype=np.float32)
                )
                chain_fx_curves.setdefault(ch_idx, {})[(stage_spec, param_name)] = arr

        max_chain_lat = 0
        if not self._chains:
            wet = dry.copy()
        else:
            any_solo = any(c.solo for c in self._chains)
            rendered_chains: list[tuple[np.ndarray, int]] = []
            for idx, ch in enumerate(self._chains):
                if any_solo:
                    if not ch.solo or ch.mute:
                        continue
                elif ch.mute:
                    continue
                lo, hi = ch.selector_range
                fade_lo, fade_hi = (
                    ch.selector_fade
                    if isinstance(ch.selector_fade, tuple)
                    else (float(ch.selector_fade), float(ch.selector_fade))
                )
                if selector_curve is not None:
                    z_gain_arr = _zone_gain_array(
                        selector_curve, lo, hi, fade_lo, fade_hi
                    )
                    if float(np.max(z_gain_arr)) <= 0.0:
                        continue
                    z_gain: float | np.ndarray = z_gain_arr.astype(np.float64)
                else:
                    z_val = _zone_gain(selector_scalar, lo, hi, fade_lo, fade_hi)
                    if z_val <= 0.0:
                        continue
                    z_gain = z_val

                proc = self._run_fx_with_curves(
                    ch.fx,
                    buf,
                    n,
                    chain_fx_curves.get(idx, {}),
                    timeline=timeline,
                    sidechain_trigger=sidechain_trigger,
                    sidechain_resolver=sidechain_resolver,
                )
                eff_gain = chain_gain_override.get(idx, ch.gain_db)
                eff_pan = chain_pan_override.get(idx, ch.pan)
                if isinstance(eff_gain, np.ndarray) and eff_gain.size < proc.shape[1]:
                    eff_gain = np.pad(
                        eff_gain, (0, proc.shape[1] - eff_gain.size), mode="edge"
                    )
                if isinstance(eff_pan, np.ndarray) and eff_pan.size < proc.shape[1]:
                    eff_pan = np.pad(
                        eff_pan, (0, proc.shape[1] - eff_pan.size), mode="edge"
                    )
                proc = _apply_gain_pan_stereo(proc, eff_gain, eff_pan)
                if isinstance(z_gain, np.ndarray):
                    if z_gain.size < proc.shape[1]:
                        z_gain = np.pad(
                            z_gain, (0, proc.shape[1] - z_gain.size), mode="edge"
                        )
                    proc = proc * z_gain[np.newaxis, :]
                else:
                    proc = proc * z_gain
                lat = _estimate_branch_latency_samples(ch.fx)
                max_chain_lat = max(max_chain_lat, lat)
                rendered_chains.append((proc, lat))

            if not rendered_chains:
                wet = np.zeros((2, n), dtype=np.float64)
            else:
                out_len = max(
                    n + max_chain_lat,
                    max(
                        proc.shape[1] + (max_chain_lat - lat)
                        for proc, lat in rendered_chains
                    ),
                )
                wet = np.zeros((2, out_len), dtype=np.float64)
                for proc, lat in rendered_chains:
                    delay_pad = max_chain_lat - lat
                    wet[:, delay_pad : delay_pad + proc.shape[1]] += proc

        post_lat = 0
        if self._post_fx is not None:
            post_lat = _estimate_branch_latency_samples(self._post_fx)
            wet_buf = AudioBuffer(wet.astype(np.float32))
            if post_fx_curves and wet.shape[1] > n:
                ext_curves = {
                    k: np.pad(v, (0, wet.shape[1] - v.size), mode="edge")
                    if v.size < wet.shape[1]
                    else v[: wet.shape[1]]
                    for k, v in post_fx_curves.items()
                }
            else:
                ext_curves = post_fx_curves
            wet = self._run_fx_with_curves(
                self._post_fx,
                wet_buf,
                wet.shape[1],
                ext_curves,
                timeline=timeline,
                sidechain_trigger=sidechain_trigger,
                sidechain_resolver=sidechain_resolver,
            )

        if self._mix < 1.0:
            total_lat = max_chain_lat + post_lat
            out_len = max(wet.shape[1], n + total_lat)
            wet = _pad_min_length(wet, out_len)
            dry_aligned = np.zeros((2, out_len), dtype=np.float64)
            dry_aligned[:, total_lat : total_lat + n] = dry
            wet = (1.0 - self._mix) * dry_aligned + self._mix * wet
        return AudioBuffer(wet.astype(np.float32))

    def validate(self, *, location: str = "audio_effect_rack") -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        for idx, ch in enumerate(self._chains):
            issues.extend(
                _validate_branch_issues(ch.fx, f"{location}.chains[{idx}]({ch.name})")
            )
        issues.extend(_validate_branch_issues(self._post_fx, f"{location}.post_fx"))
        for idx, b in enumerate(self._macro_bindings):
            try:
                self._parse_binding(b)
            except (KeyError, ValueError) as exc:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_macro_binding",
                        location=f"{location}.macro_bindings[{idx}]",
                        message=str(exc),
                        hint="Target 'chain_selector', 'fx:<stage>:<param>', '<chain>.gain_db', '<chain>.pan', or '<chain>.fx:<stage>:<param>'.",
                    )
                )
        return issues

    def inspect(self) -> dict[str, Any]:
        return {
            "type": "AudioEffectRack",
            "enabled": bool(self._enabled),
            "mix": float(self._mix),
            "chain_selector": float(self._chain_selector),
            "macros": {k: float(v) for k, v in self._macros.items()},
            "macro_bindings": [
                {
                    "macro": b.macro,
                    "target": b.target,
                    "layer": b.layer,
                    "min_value": float(b.min_value),
                    "max_value": float(b.max_value),
                    "curve": float(b.curve),
                    "enabled": bool(b.enabled),
                }
                for b in self._macro_bindings
            ],
            "chains": [
                {
                    "name": ch.name,
                    "selector_range": list(ch.selector_range),
                    "selector_fade": list(ch.selector_fade)
                    if isinstance(ch.selector_fade, tuple)
                    else [float(ch.selector_fade), float(ch.selector_fade)],
                    "gain_db": float(ch.gain_db),
                    "pan": float(ch.pan),
                    "mute": bool(ch.mute),
                    "solo": bool(ch.solo),
                    "fx": _inspect_branch(ch.fx),
                }
                for ch in self._chains
            ],
            "post_fx": _inspect_branch(self._post_fx),
        }

    def to_preset(
        self,
        name: str = "audio_effect_rack",
        *,
        tags: list[str] | None = None,
    ) -> Preset:
        """Serialize this ``AudioEffectRack`` to a ``kind='audio_effect_rack'`` ``Preset``."""
        from vibewhl.core.presets import MacroBindingSpec, Preset

        chains_data: list[dict[str, Any]] = []
        for ch in self._chains:
            fade = (
                list(ch.selector_fade)
                if isinstance(ch.selector_fade, tuple)
                else [float(ch.selector_fade), float(ch.selector_fade)]
            )
            chains_data.append(
                {
                    "name": ch.name,
                    "fx": _serialize_fx_chain_or_none(ch.fx, label=f"{name}:{ch.name}"),
                    "selector_range": list(ch.selector_range),
                    "selector_fade": fade,
                    "gain_db": float(ch.gain_db),
                    "pan": float(ch.pan),
                    "mute": bool(ch.mute),
                    "solo": bool(ch.solo),
                }
            )
        bindings = [
            MacroBindingSpec(
                macro=b.macro,
                target=b.target,
                layer=b.layer,
                min_value=float(b.min_value),
                max_value=float(b.max_value),
                curve=float(b.curve),
                enabled=bool(b.enabled),
            )
            for b in self._macro_bindings
        ]
        from vibewhl.core.modulation import serialize_modulator

        serialized_mods = {
            m_name: serialize_modulator(m_obj)
            for m_name, m_obj in self._modulators.items()
        }
        return Preset(
            name=name,
            kind="audio_effect_rack",
            tags=list(tags or []),
            macros={k: float(v) for k, v in self._macros.items()},
            macro_bindings=bindings,
            chain_selector=float(self._chain_selector),
            modulators=serialized_mods,
            mod_routes=[dict(r) for r in self._mod_routes],
            params={
                "rack_type": "audio_effect_rack",
                "enabled": bool(self._enabled),
                "mix": float(self._mix),
                "chains": chains_data,
                "post_fx": _serialize_fx_chain_or_none(
                    self._post_fx, label=f"{name}:post_fx"
                ),
            },
        )

    @classmethod
    def from_preset(cls, preset: Preset) -> AudioEffectRack:
        """Reconstruct an ``AudioEffectRack`` from a ``kind='audio_effect_rack'`` ``Preset``."""
        if preset.kind != "audio_effect_rack":
            raise ParameterValidationError(
                f"AudioEffectRack.from_preset() requires kind='audio_effect_rack', got '{preset.kind}'."
            )
        raw = dict(preset.params)
        chains: list[EffectChain] = []
        for entry in raw.get("chains", []):
            chains.append(
                EffectChain(
                    name=str(entry["name"]),
                    fx=_deserialize_fx_chain_or_none(entry.get("fx")),
                    selector_range=tuple(entry.get("selector_range", (0, 127))),  # type: ignore[arg-type]
                    selector_fade=tuple(entry.get("selector_fade", (0.0, 0.0))),  # type: ignore[arg-type]
                    gain_db=float(entry.get("gain_db", 0.0)),
                    pan=float(entry.get("pan", 0.0)),
                    mute=bool(entry.get("mute", False)),
                    solo=bool(entry.get("solo", False)),
                )
            )
        bindings = [
            MacroBinding(
                macro=b.macro,
                target=b.target,
                min_value=b.min_value,
                max_value=b.max_value,
                curve=b.curve,
                layer=b.layer,
                enabled=b.enabled,
            )
            for b in preset.macro_bindings
        ]
        rack = cls(
            chains=chains,
            post_fx=_deserialize_fx_chain_or_none(raw.get("post_fx")),
            macros=dict(preset.macros),
            macro_bindings=bindings,
            chain_selector=float(preset.chain_selector),
            enabled=bool(raw.get("enabled", True)),
            mix=float(raw.get("mix", 1.0)),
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

    def clone(self) -> AudioEffectRack:
        """Return an independent deep copy of this AudioEffectRack with isolated chain DSP state."""
        return copy.deepcopy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> AudioEffectRack:
        def _clone_fx(fx_obj: Any) -> Any:
            clone_fn = getattr(fx_obj, "clone", None)
            if callable(clone_fn):
                return clone_fn()
            return copy.deepcopy(fx_obj, memo)

        cloned_chains = [
            EffectChain(
                name=ch.name,
                fx=_clone_fx(ch.fx),
                selector_range=ch.selector_range,
                selector_fade=ch.selector_fade,
                gain_db=ch.gain_db,
                pan=ch.pan,
                mute=ch.mute,
                solo=ch.solo,
            )
            for ch in self._chains
        ]
        post_fx_copy = (
            self._post_fx.clone()
            if hasattr(self._post_fx, "clone") and callable(self._post_fx.clone)
            else copy.deepcopy(self._post_fx, memo)
        )
        cloned = AudioEffectRack(
            chains=cloned_chains,
            post_fx=post_fx_copy,
            macros=dict(self._macros),
            macro_bindings=[copy.deepcopy(b, memo) for b in self._macro_bindings],
            chain_selector=self._chain_selector,
            enabled=self._enabled,
            mix=self._mix,
        )
        cloned._modulators = copy.deepcopy(self._modulators, memo)
        cloned._mod_routes = [dict(r) for r in self._mod_routes]
        memo[id(self)] = cloned
        return cloned

    def with_overrides(
        self, overrides: Mapping[str, float] | None = None
    ) -> AudioEffectRack:
        """Return a cloned rack with scalar macro/chain_selector/mix overrides applied."""
        cloned = self.clone()
        if not overrides:
            return cloned
        for raw_key, val in overrides.items():
            key = str(raw_key).strip()
            if key == "chain_selector":
                cloned.chain_selector = float(val)
            elif key == "mix":
                cloned.mix = float(val)
            elif key == "enabled":
                cloned.enabled = bool(float(val) >= 0.5)
            elif key in MACRO_NAMES:
                cloned.set_macro(key, float(val))
        return cloned

    def iter_assets(self) -> Iterator[AssetReference]:
        """Yield external assets referenced by all parallel chains and post_fx."""
        rack_label = "AudioEffectRack"
        for chain in self._chains:
            yield from iter_fx_assets(
                chain.fx, surface_prefix=f"{rack_label}.{chain.name}"
            )
        yield from iter_fx_assets(self._post_fx, surface_prefix=f"{rack_label}.post_fx")

    def __call__(
        self,
        buf: AudioBuffer,
        *,
        param_curves: Mapping[str, np.ndarray | float] | None = None,
    ) -> AudioBuffer:
        return self.process(buf, param_curves=param_curves)


__all__ = [
    "MACRO_NAMES",
    "AudioEffectRack",
    "ContainerStageProtocol",
    "EffectChain",
    "MacroBinding",
    "normalize_fx_chain",
]
