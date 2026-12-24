"""FXStage wrapper and Pedalboard plugin parameter validation/rebuilding."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pedalboard import (
    Chorus,
    Compressor,
    Delay,
    Distortion,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    LowpassFilter,
    LowShelfFilter,
    PeakFilter,
    Phaser,
    PitchShift,
    Reverb,
)

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.validation import ValidationIssue
from vibewhl.fx import modular as _modular
from vibewhl.fx._descriptors import (
    _ORIGINAL_METHODS,
    FX_STAGE_REGISTRY,
    _build_method_processor_and_flag,
)
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx._stage_meta import (
    _OPTIONAL_PARAM_DEFAULTS,
    _PARAM_ALIASES,
    ParallelFX,
    clone_stage_processor_helper,
    deepcopy_fx_stage_helper,
    fresh_stage_helper,
)
from vibewhl.fx.validation import (
    MAX_GAIN_DB,
    MAX_OVERSAMPLE,
    MAX_THRESHOLD_DB,
    MIN_GAIN_DB,
    MIN_OVERSAMPLE,
    MIN_THRESHOLD_DB,
    validate_db,
    validate_drive_db,
    validate_finite,
    validate_hz,
    validate_int_range,
    validate_positive,
    validate_range,
    validate_ratio,
    validate_time,
)


def _capture_plugin_config(plugin: Any) -> dict[str, Any]:
    """Capture all writable/public attributes (including enums like Resample.quality)."""
    config: dict[str, Any] = {}
    cls = type(plugin)
    for attr in dir(cls):
        if attr.startswith("_") or attr in ("is_effect", "is_instrument"):
            continue
        desc = getattr(cls, attr, None)
        if hasattr(desc, "__set__") or isinstance(desc, property):
            try:
                val = getattr(plugin, attr)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                continue
            if not callable(val):
                config[attr] = val
    inst_dict = getattr(plugin, "__dict__", None)
    if isinstance(inst_dict, dict):
        for attr, val in inst_dict.items():
            if (
                not attr.startswith("_")
                and attr not in ("is_effect", "is_instrument")
                and not callable(val)
            ):
                config[attr] = val
    return config


def _validate_plugin_param(plugin: Any, key: str, value: float) -> float:
    """Validate a single numeric parameter update for a raw Pedalboard plugin stage."""
    if isinstance(plugin, (HighpassFilter, LowpassFilter)):
        if key == "cutoff_frequency_hz":
            return validate_hz(key, value)
    elif isinstance(plugin, (PeakFilter, LowShelfFilter, HighShelfFilter)):
        if key == "cutoff_frequency_hz":
            return validate_hz(key, value)
        if key == "gain_db":
            return validate_db(key, value)
        if key == "q":
            return validate_positive(key, value)
    elif isinstance(plugin, Compressor):
        if key == "threshold_db":
            return validate_db(
                key, value, min_db=MIN_THRESHOLD_DB, max_db=MAX_THRESHOLD_DB
            )
        if key == "ratio":
            return validate_ratio(key, value)
        if key in ("attack_ms", "release_ms"):
            return validate_time(key, value, allow_zero=False, unit="ms")
    elif isinstance(plugin, Distortion):
        if key == "drive_db":
            return validate_drive_db(key, value)
    elif isinstance(plugin, Gain):
        if key == "gain_db":
            return validate_db(key, value, min_db=MIN_GAIN_DB, max_db=MAX_GAIN_DB)
    elif isinstance(plugin, Delay):
        if key == "delay_seconds":
            return validate_time(key, value, allow_zero=True, unit="s")
        if key in ("feedback", "mix"):
            return validate_range(key, value, min_value=0.0, max_value=1.0)
    elif isinstance(plugin, Reverb):
        if key in ("room_size", "damping", "wet_level", "dry_level", "width"):
            return validate_range(key, value, min_value=0.0, max_value=1.0)
    elif isinstance(plugin, Chorus):
        if key == "rate_hz":
            return validate_hz(key, value, allow_zero=True)
        if key in ("depth", "mix"):
            return validate_range(key, value, min_value=0.0, max_value=1.0)
    elif isinstance(plugin, Phaser):
        if key == "rate_hz":
            return validate_hz(key, value, allow_zero=True)
        if key in ("depth", "mix"):
            return validate_range(key, value, min_value=0.0, max_value=1.0)
        if key == "feedback":
            return validate_range(key, value, min_value=-1.0, max_value=1.0)
    elif isinstance(plugin, PitchShift) and key == "semitones":
        return validate_range(
            key, value, min_value=-72.0, max_value=72.0, unit="semitones"
        )
    return validate_finite(key, value)


def _rebuild_plugin(
    plugin: Any, base_config: dict[str, Any], overrides: dict[str, float]
) -> Any:
    """Rebuild a plugin preserving non-numeric settings (e.g. Resample.quality)."""
    merged = dict(base_config)
    merged.update(_capture_plugin_config(plugin))
    merged.update(overrides)
    cls = type(plugin)
    try:
        return cls(**merged)
    except TypeError:
        inst = cls(**overrides)
        for attr, val in merged.items():
            if attr not in overrides:
                try:
                    setattr(inst, attr, val)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    continue
        return inst


@dataclass
class FXStage:
    """One wrapped FXChain slot with per-slot ``enabled`` and wet/dry ``mix``.

    ``processor`` is either a Pedalboard plugin (``is_plugin=True``) or a
    callable ``AudioBuffer -> AudioBuffer``.  Built-in fluent stages also keep
    their original method name and keyword parameters so individual parameters
    can be targeted by automation/modulation or changed via ``set_param``.
    """

    processor: Any
    is_plugin: bool = False
    name: str = "stage"
    enabled: bool = True
    mix: float = 1.0
    method_name: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    plugin_config: dict[str, Any] = field(default_factory=dict)
    stream_safe: bool = False

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.mix = float(self.mix)
        self.stream_safe = bool(self.stream_safe)
        if not self.name:
            self.name = "stage"

    def reset(self) -> None:
        """Clear internal DSP state for Pedalboard plugin or stateful callable stages."""
        if hasattr(self.processor, "reset") and callable(self.processor.reset):
            self.processor.reset()

    def __call__(self, buf: AudioBuffer, *, reset: bool = True) -> AudioBuffer:
        return self.process(buf, reset=reset)

    def process_wet(self, buf: AudioBuffer, *, reset: bool = True) -> AudioBuffer:
        """Run the underlying processor on ``buf`` without applying slot enabled/mix."""
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if self.is_plugin:
            if (
                isinstance(self.processor, Reverb)
                and self.params.get("mix") is not None
                and float(self.params["mix"]) <= 0.0
            ):
                return AudioBuffer(buf.data.copy())
            out = run_pedalboard([self.processor], buf.data, SAMPLE_RATE, reset=reset)
            return AudioBuffer(out).pad_or_trim(buf.num_samples)
        if hasattr(self.processor, "process") and hasattr(self.processor, "reset"):
            raw_out = self.processor.process(buf, reset=reset)
        else:
            raw_out = self.processor(buf)
        if not isinstance(raw_out, AudioBuffer):
            raw_out = AudioBuffer.from_array(np.asarray(raw_out))
        # Callable stages may legitimately EXTEND length (reverb/delay tails);
        # length preservation is the chain mixer's job (see process()).
        return raw_out

    def process(self, buf: AudioBuffer, *, reset: bool = True) -> AudioBuffer:
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self.enabled or self.mix <= 0.0:
            return AudioBuffer(buf.data.copy())
        wet = self.process_wet(buf, reset=reset)
        if self.mix < 1.0:
            m = float(np.clip(self.mix, 0.0, 1.0))
            align_fn = getattr(self.processor, "align_dry", None)
            dry_src = align_fn(buf) if callable(align_fn) else buf
            length = max(dry_src.num_samples, wet.num_samples)
            dry_aligned = dry_src.pad_or_trim(length)
            wet_aligned = wet.pad_or_trim(length)
            out = (
                dry_aligned.data.astype(np.float32) * (1.0 - m)
                + wet_aligned.data.astype(np.float32) * m
            )
            return AudioBuffer(out.astype(np.float32))
        return wet

    def set_enabled(self, enabled: bool) -> FXStage:
        self.enabled = bool(enabled)
        return self

    def set_mix(self, mix: float) -> FXStage:
        self.mix = float(np.clip(float(mix), 0.0, 1.0))
        return self

    def inspect(self) -> dict[str, Any]:
        """Return a read-only dictionary snapshot of this stage's configuration."""
        return {
            "name": self.name,
            "enabled": self.enabled,
            "mix": self.mix,
            "method_name": self.method_name,
            "is_plugin": self.is_plugin,
            "params": dict(self.params),
        }

    def _resolve_value(self, raw: str, key: str, value: float) -> float:
        # The bitcrusher "sample_rate" alias denotes Hz, but the real parameter is a
        # divisor: convert Hz -> divisor instead of feeding 48000 as a divisor (silence).
        if raw == "sample_rate" and key == "sample_rate_div":
            v = float(value)
            return float(SAMPLE_RATE) / v if v > 0 else 1.0
        return float(value)

    def _parse_parallel_weight_index(self, param: str) -> int | None:
        if not isinstance(self.processor, ParallelFX):
            return None
        m = re.match(
            r"^(?:weight_?|branch_?|w|weights[.:])(\d+)$",
            str(param).strip(),
            flags=re.IGNORECASE,
        )
        if m is None:
            return None
        return int(m.group(1))

    def _is_stage_mix_param(self, key: str) -> bool:
        return key == "stage_mix" or (key == "mix" and "mix" not in self.params)

    def param_name(self, param: str) -> str:
        """Resolve convenient parameter aliases to this stage's real kwarg name."""
        raw = str(param).strip()
        low = raw.lower()
        if low == "enabled":
            return "enabled"
        if low == "stage_mix":
            return "stage_mix"
        w_idx = self._parse_parallel_weight_index(raw)
        if w_idx is not None:
            return f"weight_{w_idx}"
        desc = FX_STAGE_REGISTRY.get(self.method_name or self.name)
        aliases = (
            dict(desc.param_aliases)
            if desc is not None and desc.param_aliases
            else _PARAM_ALIASES.get(self.method_name or self.name, {})
        )
        key = aliases.get(raw, raw)
        if key == "mix" and "mix" not in self.params:
            return "mix"
        if self.params and key not in self.params:
            if raw in self.params:
                return raw
            for candidate in self.params:
                if candidate.lower() == low:
                    return str(candidate)
                if aliases.get(str(candidate), str(candidate)) == key:
                    return str(candidate)
        return key

    def get_param(self, param: str) -> float:
        key = self.param_name(param)
        if key == "enabled":
            return 1.0 if self.enabled else 0.0
        if self._is_stage_mix_param(key):
            return float(self.mix)
        w_idx = self._parse_parallel_weight_index(key)
        if w_idx is not None:
            assert isinstance(self.processor, ParallelFX)
            if not (0 <= w_idx < len(self.processor.weights)):
                raise KeyError(
                    f"ParallelFX stage '{self.name}' weight index {w_idx} out of range "
                    f"(0..{len(self.processor.weights) - 1})"
                )
            return float(self.processor.weights[w_idx])
        if getattr(self.processor, "_is_fx_container_stage", False):
            if key == "chain_selector":
                return float(self.processor.chain_selector)
            macros = getattr(self.processor, "macros", None)
            if isinstance(macros, dict) and key in macros:
                return float(macros[key])
            avail = [
                "enabled",
                "stage_mix",
                "mix",
                "chain_selector",
                *sorted(macros or ()),
            ]
            raise KeyError(
                f"FX container stage '{self.name}' has no parameter '{param}'. "
                f"Available: {', '.join(avail)}"
            )
        if key not in self.params:
            raise KeyError(
                f"FX stage '{self.name}' (index method '{self.method_name}') has no parameter "
                f"'{param}'. Available: {', '.join(self.params) or '(none)'}"
            )
        val = self.params[key]
        if val is None and key in self.plugin_config:
            val = self.plugin_config[key]
        if val is None:
            val = _OPTIONAL_PARAM_DEFAULTS.get((self.method_name or self.name, key))
        if val is None:
            raise TypeError(
                f"FX stage '{self.name}' parameter '{param}' is unset (None)"
            )
        return float(val)

    @staticmethod
    def _clear_conflicting_blend_keys(params: dict[str, Any], updated_key: str) -> None:
        if updated_key == "mix":
            for legacy in ("wet", "dry", "wet_level", "dry_level", "depth", "amount"):
                if legacy in params:
                    params[legacy] = None
        elif (
            updated_key in ("wet", "dry", "wet_level", "dry_level", "depth", "amount")
            and "mix" in params
        ):
            params["mix"] = None

    def set_param(self, param: str, value: float) -> FXStage:
        key = self.param_name(param)
        if key == "enabled":
            self.enabled = bool(float(value) >= 0.5)
            return self
        if self._is_stage_mix_param(key):
            self.mix = float(np.clip(float(value), 0.0, 1.0))
            return self
        w_idx = self._parse_parallel_weight_index(key)
        if w_idx is not None:
            assert isinstance(self.processor, ParallelFX)
            if not (0 <= w_idx < len(self.processor.weights)):
                raise KeyError(
                    f"ParallelFX stage '{self.name}' weight index {w_idx} out of range "
                    f"(0..{len(self.processor.weights) - 1})"
                )
            self.processor.weights[w_idx] = float(value)
            if isinstance(self.params.get("weights"), list) and w_idx < len(
                self.params["weights"]
            ):
                self.params["weights"][w_idx] = float(value)
            return self
        if getattr(self.processor, "_is_fx_container_stage", False):
            val_f = validate_finite(str(param), value)
            if key == "chain_selector":
                self.processor.chain_selector = val_f
                return self
            macros = getattr(self.processor, "macros", None)
            if isinstance(macros, dict) and key in macros:
                self.processor.set_macro(key, val_f)
                return self
            avail = [
                "enabled",
                "stage_mix",
                "mix",
                "chain_selector",
                *sorted(macros or ()),
            ]
            raise KeyError(
                f"FX container stage '{self.name}' has no parameter '{param}'. "
                f"Available: {', '.join(avail)}"
            )
        if key not in self.params:
            raise KeyError(
                f"FX stage '{self.name}' has no parameter '{param}'. "
                f"Available: {', '.join(self.params) or '(none)'}"
            )
        val_f = validate_finite(str(param), value)
        next_params = dict(self.params)
        self._clear_conflicting_blend_keys(next_params, key)
        if (
            isinstance(self.params[key], int)
            and not isinstance(self.params[key], bool)
            and isinstance(value, (int, np.integer))
            and not isinstance(value, bool)
            and not (str(param) == "sample_rate" and key == "sample_rate_div")
        ):
            next_params[key] = int(value)
        else:
            next_params[key] = self._resolve_value(str(param), key, val_f)
        if self.method_name is not None:
            processor, _ = _build_method_processor_and_flag(
                self.method_name, next_params
            )
        elif self.is_plugin:
            _validate_plugin_param(self.processor, key, next_params[key])
            processor = _rebuild_plugin(self.processor, self.plugin_config, next_params)
            self.plugin_config = _capture_plugin_config(processor)
        else:
            raise KeyError(f"FX stage '{self.name}' does not support parameter updates")
        self.processor = processor
        self.params = next_params
        return self

    def make_processor(self, overrides: dict[str, float] | None = None) -> Any:
        """Return a processor rebuilt with ``overrides`` merged over stored params."""
        if not overrides:
            return self.processor
        inner_overrides: dict[str, float] = {}
        weight_overrides: dict[int, float] = {}
        for raw_key, val in overrides.items():
            key = self.param_name(raw_key)
            if key == "enabled" or self._is_stage_mix_param(key):
                continue
            w_idx = self._parse_parallel_weight_index(key)
            if w_idx is not None:
                assert isinstance(self.processor, ParallelFX)
                if not (0 <= w_idx < len(self.processor.weights)):
                    raise KeyError(
                        f"ParallelFX stage '{self.name}' weight index {w_idx} out of range"
                    )
                weight_overrides[w_idx] = float(val)
                continue
            inner_overrides[raw_key] = float(val)
        if weight_overrides:
            assert isinstance(self.processor, ParallelFX)
            new_weights = list(self.processor.weights)
            for idx, wval in weight_overrides.items():
                new_weights[idx] = wval
            return ParallelFX(
                self.processor.chains,
                new_weights,
                enabled=self.processor.enabled,
                mix=self.processor.mix,
            )
        if not inner_overrides:
            return self.processor
        if getattr(self.processor, "_is_fx_container_stage", False):
            macros = getattr(self.processor, "macros", None)
            valid_keys = {"chain_selector", *(macros or ())}
            resolved_overrides: dict[str, float] = {}
            for raw_key, val in inner_overrides.items():
                key = self.param_name(raw_key)
                if key not in valid_keys:
                    raise KeyError(
                        f"FX container stage '{self.name}' has no parameter '{raw_key}'. "
                        f"Available: {', '.join(sorted(valid_keys))}"
                    )
                resolved_overrides[key] = float(val)
            if hasattr(self.processor, "with_overrides"):
                return self.processor.with_overrides(resolved_overrides)
            return self.processor.clone()
        if self.method_name is not None and self.params:
            new_params = dict(self.params)
            for raw_key, val in inner_overrides.items():
                key = self.param_name(raw_key)
                if key not in new_params:
                    raise KeyError(
                        f"FX stage '{self.name}' has no parameter '{raw_key}'. "
                        f"Available: {', '.join(new_params)}"
                    )
                self._clear_conflicting_blend_keys(new_params, key)
                new_params[key] = self._resolve_value(str(raw_key), key, float(val))
            return _build_method_processor_and_flag(self.method_name, new_params)[0]
        if self.is_plugin:
            params = dict(self.params)
            for raw_key, val in inner_overrides.items():
                key = self.param_name(raw_key)
                if key not in params:
                    raise KeyError(
                        f"FX stage '{self.name}' has no parameter '{raw_key}'."
                    )
                params[key] = self._resolve_value(str(raw_key), key, float(val))
            return _rebuild_plugin(self.processor, self.plugin_config, params)
        raise KeyError(f"FX stage '{self.name}' does not expose modulatable parameters")

    def _clone_processor(
        self,
        params: dict[str, Any],
        overrides: dict[str, float] | None = None,
        memo: dict[int, Any] | None = None,
    ) -> Any:
        """Build a fresh, state-isolated processor for ``fresh_stage`` / ``__deepcopy__``."""
        return clone_stage_processor_helper(
            self,
            params,
            overrides,
            memo,
            _ORIGINAL_METHODS,
            _build_method_processor_and_flag,
            _rebuild_plugin,
        )

    def fresh_stage(self, overrides: dict[str, float] | None = None) -> FXStage:
        return fresh_stage_helper(self, overrides, _capture_plugin_config)

    def clone(self) -> FXStage:
        """Return an independent deep copy of this FXStage with isolated DSP state."""
        return copy.deepcopy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> FXStage:
        return deepcopy_fx_stage_helper(self, memo, _capture_plugin_config)

    def _validate_lambda_stage_params(self, location: str) -> list[ValidationIssue]:
        """Validate built-in lambda-wrapped stages whose builders defer domain checks."""
        issues: list[ValidationIssue] = []
        method = self.method_name
        p = self.params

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
                validate_int_range(
                    "order", p.get("order", 4), min_value=1, max_value=12
                )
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

    def validate(self, *, location: str = "fx_stage") -> list[ValidationIssue]:
        """Preflight-validate this FX stage without running DSP or Faust compilation."""
        issues: list[ValidationIssue] = []
        if (
            isinstance(self.mix, bool)
            or not isinstance(self.mix, (int, float, np.floating))
            or not np.isfinite(float(self.mix))
            or not (0.0 <= float(self.mix) <= 1.0)
        ):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_fx_stage_mix",
                    location=f"{location}.mix",
                    message=f"FX stage '{self.name}' mix must be a finite number in [0.0, 1.0], got {self.mix!r}.",
                    hint="Set stage mix to a float between 0.0 and 1.0.",
                )
            )

        # Nested racks and chains (FrequencySplitFX, ParallelFX, MidSideFX, FXChain)
        if hasattr(self.processor, "validate") and callable(self.processor.validate):
            issues.extend(self.processor.validate(location=location))
            return issues

        if self.method_name is not None:
            lambda_issues = self._validate_lambda_stage_params(location)
            issues.extend(lambda_issues)
            if not lambda_issues and self.method_name in _ORIGINAL_METHODS:
                try:
                    _build_method_processor_and_flag(
                        self.method_name, dict(self.params)
                    )
                except (ValueError, TypeError, FileNotFoundError) as exc:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="invalid_fx_stage_param",
                            location=location,
                            message=str(exc),
                            hint=f"Check parameters for FX stage '{self.name}' ({self.method_name}).",
                        )
                    )
            return issues

        if self.is_plugin:
            for key, val in self.params.items():
                if val is None or isinstance(val, (str, bool)):
                    continue
                try:
                    _validate_plugin_param(self.processor, key, val)
                except (ValueError, TypeError) as exc:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="invalid_fx_stage_param",
                            location=f"{location}.{key}",
                            message=str(exc),
                            hint=f"Provide a valid value for plugin parameter '{key}'.",
                        )
                    )
            return issues

        if self.processor is not None and not (
            callable(self.processor)
            or (hasattr(self.processor, "process") and callable(self.processor.process))
        ):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_fx_processor",
                    location=location,
                    message=(
                        f"FX stage '{self.name}' processor of type "
                        f"{type(self.processor).__name__} is not callable or processible."
                    ),
                    hint="Provide a Pedalboard plugin, FX rack, or callable(AudioBuffer) -> AudioBuffer.",
                )
            )
        return issues
