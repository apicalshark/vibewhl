"""FXStage, ParallelFX, and Pedalboard plugin parameter helpers."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from pedalboard import (
    BrickwallLimiter,
    Chorus,
    Compressor,
    Delay,
    Distortion,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    LowpassFilter,
    LowShelfFilter,
    NoiseGate,
    PeakFilter,
    Phaser,
    PitchShift,
    Reverb,
)

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx._descriptors import FX_STAGE_REGISTRY, _build_method_processor
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx.validation import (
    MAX_GAIN_DB,
    MAX_THRESHOLD_DB,
    MIN_GAIN_DB,
    MIN_THRESHOLD_DB,
    validate_db,
    validate_drive_db,
    validate_finite,
    validate_hz,
    validate_positive,
    validate_range,
    validate_ratio,
    validate_time,
)

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain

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
            if not attr.startswith("_") and attr not in ("is_effect", "is_instrument") and not callable(val):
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
            return validate_db(key, value, min_db=MIN_THRESHOLD_DB, max_db=MAX_THRESHOLD_DB)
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
        return validate_range(key, value, min_value=-72.0, max_value=72.0, unit="semitones")
    return validate_finite(key, value)


def _rebuild_plugin(plugin: Any, base_config: dict[str, Any], overrides: dict[str, float]) -> Any:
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

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.mix = float(self.mix)
        if not self.name:
            self.name = "stage"

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)

    def process_wet(self, buf: AudioBuffer) -> AudioBuffer:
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
            out = run_pedalboard([self.processor], buf.data, SAMPLE_RATE)
            return AudioBuffer(out).pad_or_trim(buf.num_samples)
        out = self.processor(buf)
        if not isinstance(out, AudioBuffer):
            out = AudioBuffer.from_array(np.asarray(out))
        # Callable stages may legitimately EXTEND length (reverb/delay tails);
        # length preservation is the chain mixer's job (see process()).
        return out

    def process(self, buf: AudioBuffer) -> AudioBuffer:
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self.enabled or self.mix <= 0.0:
            return AudioBuffer(buf.data.copy())
        wet = self.process_wet(buf)
        if self.mix < 1.0:
            m = float(np.clip(self.mix, 0.0, 1.0))
            length = max(buf.num_samples, wet.num_samples)
            dry_aligned = buf.pad_or_trim(length)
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
            raise TypeError(f"FX stage '{self.name}' parameter '{param}' is unset (None)")
        return float(val)

    @staticmethod
    def _clear_conflicting_blend_keys(params: dict[str, Any], updated_key: str) -> None:
        if updated_key == "mix":
            for legacy in ("wet", "dry", "wet_level", "dry_level", "depth", "amount"):
                if legacy in params:
                    params[legacy] = None
        elif updated_key in ("wet", "dry", "wet_level", "dry_level", "depth", "amount") and "mix" in params:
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
            if isinstance(self.params.get("weights"), list) and w_idx < len(self.params["weights"]):
                self.params["weights"][w_idx] = float(value)
            return self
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
            processor = _build_method_processor(self.method_name, next_params)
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
            return _build_method_processor(self.method_name, new_params)
        if self.is_plugin:
            params = dict(self.params)
            for raw_key, val in inner_overrides.items():
                key = self.param_name(raw_key)
                if key not in params:
                    raise KeyError(f"FX stage '{self.name}' has no parameter '{raw_key}'.")
                params[key] = self._resolve_value(str(raw_key), key, float(val))
            return _rebuild_plugin(self.processor, self.plugin_config, params)
        raise KeyError(f"FX stage '{self.name}' does not expose modulatable parameters")

    def fresh_stage(self, overrides: dict[str, float] | None = None) -> FXStage:
        params = dict(self.params)
        next_enabled = self.enabled
        next_mix = self.mix
        if isinstance(params.get("weights"), list):
            params["weights"] = list(params["weights"])
        for raw_key, value in (overrides or {}).items():
            key = self.param_name(raw_key)
            if key == "enabled":
                next_enabled = bool(float(value) >= 0.5)
                continue
            if self._is_stage_mix_param(key):
                next_mix = float(np.clip(float(value), 0.0, 1.0))
                continue
            w_idx = self._parse_parallel_weight_index(key)
            if w_idx is not None:
                assert isinstance(self.processor, ParallelFX)
                if not (0 <= w_idx < len(self.processor.weights)):
                    raise KeyError(
                        f"ParallelFX stage '{self.name}' weight index {w_idx} out of range"
                    )
                if isinstance(params.get("weights"), list) and w_idx < len(params["weights"]):
                    params["weights"][w_idx] = float(value)
                continue
            if key not in params:
                raise KeyError(f"FX stage '{self.name}' has no parameter '{raw_key}'.")
            params[key] = self._resolve_value(str(raw_key), key, float(value))
        return FXStage(
            processor=self.make_processor(overrides),
            is_plugin=self.is_plugin,
            name=self.name,
            enabled=next_enabled,
            mix=next_mix,
            method_name=self.method_name,
            params=params,
            plugin_config=dict(self.plugin_config),
        )


class ParallelFX:
    """Parallel multi-chain FX container (Patcher-lite) with linear branch weights.

    Each branch receives the same input buffer; outputs are summed with
    ``weights`` (default equal weights ``1/n``).  An empty branch is dry.
    """

    def __init__(
        self,
        chains: Sequence[FXChain | Callable[[AudioBuffer], AudioBuffer] | None],
        weights: Sequence[float] | None = None,
        *,
        enabled: bool = True,
        mix: float = 1.0,
    ) -> None:
        self.chains: list[Any] = list(chains)
        if not self.chains:
            raise ValueError("ParallelFX requires at least one chain/branch")
        if weights is None:
            n = len(self.chains)
            self.weights = [1.0 / float(n)] * n
        else:
            if len(weights) == 0:
                raise ValueError("ParallelFX weights cannot be empty")
            if len(weights) != len(self.chains):
                raise ValueError(
                    f"ParallelFX: expected {len(self.chains)} weights, got {len(weights)}"
                )
            self.weights = [float(w) for w in weights]
        self.enabled = bool(enabled)
        self.mix = float(np.clip(float(mix), 0.0, 1.0))

    def process(
        self,
        buf: AudioBuffer,
        *,
        weight_curves: Mapping[int, np.ndarray] | None = None,
    ) -> AudioBuffer:
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self.enabled or self.mix <= 0.0:
            return AudioBuffer(buf.data.copy())
        n = buf.num_samples
        out = np.zeros((2, n), dtype=np.float64)
        for idx, (branch, weight) in enumerate(zip(self.chains, self.weights, strict=True)):
            if branch is None:
                branch_out = buf.data
            elif hasattr(branch, "process") and callable(branch.process):
                branch_out = branch.process(AudioBuffer(buf.data.copy())).pad_or_trim(n).data
            elif callable(branch):
                branch_out = branch(AudioBuffer(buf.data.copy()))
                if not isinstance(branch_out, AudioBuffer):
                    branch_out = AudioBuffer.from_array(np.asarray(branch_out))
                branch_out = branch_out.pad_or_trim(n).data
            else:
                raise TypeError(f"ParallelFX branch {type(branch).__name__} is not processible")
            if weight_curves is not None and idx in weight_curves:
                w_arr = np.asarray(weight_curves[idx], dtype=np.float64).reshape(-1)
                if w_arr.size == 0:
                    w_arr = np.full(n, float(weight), dtype=np.float64)
                elif w_arr.size < n:
                    w_arr = np.pad(w_arr, (0, n - w_arr.size), mode="edge")
                else:
                    w_arr = w_arr[:n]
                out += w_arr[np.newaxis, :] * np.asarray(branch_out, dtype=np.float64)
            else:
                out += float(weight) * np.asarray(branch_out, dtype=np.float64)
        if self.mix < 1.0:
            out = (1.0 - self.mix) * buf.data.astype(np.float64) + self.mix * out
        return AudioBuffer(out.astype(np.float32))

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


# Mapping from FXChain method parameter names to Pedalboard plugin attributes
# when the two differ (enables in-place parameter updates during streaming).
_PLUGIN_ATTR_MAP: dict[str, str] = {
    "cutoff_hz": "cutoff_frequency_hz",
}

_OPTIONAL_PARAM_DEFAULTS: dict[tuple[str, str], float] = {
    ("reverb", "wet_level"): 0.25,
    ("reverb", "dry_level"): 0.85,
    ("convolution_reverb", "wet"): 0.28,
    ("convolution_reverb", "dry"): 1.0,
    ("shimmer_reverb", "wet"): 0.35,
    ("shimmer_reverb", "dry"): 1.0,
    ("supermassive_reverb", "wet"): 0.35,
    ("supermassive_reverb", "dry"): 1.0,
    ("lomm", "depth"): 0.5,
    ("dispersion", "amount"): 0.7,
}

# Common user-facing parameter aliases for built-in FX stages.
_PARAM_ALIASES: dict[str, dict[str, str]] = {
    "highpass": {
        "cutoff": "cutoff_hz",
        "freq": "cutoff_hz",
        "frequency": "cutoff_hz",
        "cutoff_frequency_hz": "cutoff_hz",
    },
    "lowpass": {
        "cutoff": "cutoff_hz",
        "freq": "cutoff_hz",
        "frequency": "cutoff_hz",
        "cutoff_frequency_hz": "cutoff_hz",
    },
    "peak_eq": {
        "cutoff": "cutoff_hz",
        "freq": "cutoff_hz",
        "frequency": "cutoff_hz",
        "cutoff_frequency_hz": "cutoff_hz",
        "gain": "gain_db",
    },
    "low_shelf": {
        "cutoff": "cutoff_hz",
        "freq": "cutoff_hz",
        "frequency": "cutoff_hz",
        "cutoff_frequency_hz": "cutoff_hz",
        "gain": "gain_db",
    },
    "high_shelf": {
        "cutoff": "cutoff_hz",
        "freq": "cutoff_hz",
        "frequency": "cutoff_hz",
        "cutoff_frequency_hz": "cutoff_hz",
        "gain": "gain_db",
    },
    "compressor": {
        "threshold": "threshold_db",
        "ratio": "ratio",
        "attack": "attack_ms",
        "release": "release_ms",
    },
    "noise_gate": {
        "threshold": "threshold_db",
        "ratio": "ratio",
        "attack": "attack_ms",
        "release": "release_ms",
    },
    "limiter": {
        "ceiling": "ceiling_db",
        "threshold": "ceiling_db",
        "release": "release_ms",
        "lookahead": "lookahead_ms",
    },
    "clipper": {
        "ceiling": "ceiling_db",
        "drive": "drive_db",
    },
    "multiband_compressor": {
        "crossovers": "crossover_hz",
        "threshold": "threshold_db",
        "attack": "attack_ms",
        "release": "release_ms",
        "makeup": "makeup_db",
    },
    "delay": {"time": "delay_seconds", "delay": "delay_seconds", "wet": "mix"},
    "reverb": {
        "wet": "wet_level",
        "dry": "dry_level",
        "room": "room_size",
        "size": "room_size",
        "damp": "damping",
        "width": "width",
    },
    "distortion": {"drive": "drive_db", "gain": "drive_db"},
    "gain": {"gain": "gain_db"},
    "pitch_shift": {"pitch": "semitones"},
    "de_esser": {"freq": "freq_hz", "threshold": "threshold_db"},
    "convolution_reverb": {
        "rt60": "rt60_sec",
        "pre_delay": "pre_delay_ms",
        "highpass": "hp_hz",
        "lowpass": "lp_hz",
        "ir": "ir_path",
    },
    "tempo_delay": {"fb": "feedback"},
    "haas_delay": {"delay": "delay_ms", "wet": "mix"},
    "channel_utility": {"gain": "gain_db"},
    "bitcrusher": {"bit_depth": "bits", "sample_rate": "sample_rate_div"},
    "flanger": {"rate": "rate_hz"},
    "phaser": {"rate": "rate_hz"},
    "resonant_filter": {
        "cutoff": "cutoff_hz",
        "freq": "cutoff_hz",
        "frequency": "cutoff_hz",
        "cutoff_frequency_hz": "cutoff_hz",
    },
    "bass_booster": {"freq": "freq_hz", "gain": "gain_db"},
    "dynamic_eq": {
        "freq": "freq_hz",
        "cutoff": "freq_hz",
        "frequency": "freq_hz",
        "threshold": "threshold_db",
        "attack": "attack_ms",
        "release": "release_ms",
        "max_cut": "max_cut_db",
    },
    "shimmer_reverb": {
        "wet": "wet",
        "dry": "dry",
        "rt60": "rt60_sec",
        "shift": "shift_semitones",
        "fb": "feedback",
    },
    "supermassive_reverb": {
        "wet": "wet",
        "dry": "dry",
        "rt60": "rt60_sec",
        "shift": "shift_semitones",
        "fb": "feedback",
    },
    "console_strip": {
        "hpf": "hpf_hz",
        "lpf": "lpf_hz",
        "threshold": "threshold_db",
        "ratio": "ratio",
    },
    "optical_leveler": {"threshold": "threshold_db", "attack": "attack_ms", "release": "release_ms"},
    "multiband_saturator": {"drive": "drive_db", "mode": "style"},
    "eq_highpass": {"cutoff": "cutoff_frequency_hz", "cutoff_hz": "cutoff_frequency_hz", "freq": "cutoff_frequency_hz"},
    "eq_low_shelf": {"cutoff": "cutoff_frequency_hz", "cutoff_hz": "cutoff_frequency_hz", "freq": "cutoff_frequency_hz", "gain": "gain_db"},
    "eq_mud_peak": {"cutoff": "cutoff_frequency_hz", "cutoff_hz": "cutoff_frequency_hz", "freq": "cutoff_frequency_hz", "gain": "gain_db"},
    "eq_mid_peak": {"cutoff": "cutoff_frequency_hz", "cutoff_hz": "cutoff_frequency_hz", "freq": "cutoff_frequency_hz", "gain": "gain_db"},
    "eq_deharsh_peak": {"cutoff": "cutoff_frequency_hz", "cutoff_hz": "cutoff_frequency_hz", "freq": "cutoff_frequency_hz", "gain": "gain_db"},
    "eq_presence_peak": {"cutoff": "cutoff_frequency_hz", "cutoff_hz": "cutoff_frequency_hz", "freq": "cutoff_frequency_hz", "gain": "gain_db"},
    "eq_air_shelf": {"cutoff": "cutoff_frequency_hz", "cutoff_hz": "cutoff_frequency_hz", "freq": "cutoff_frequency_hz", "gain": "gain_db"},
    "glue_compressor": {"threshold": "threshold_db", "attack": "attack_ms", "release": "release_ms"},
    "ultrasonic_lowpass": {"cutoff": "cutoff_hz", "freq": "cutoff_hz", "frequency": "cutoff_hz"},
    "soft_clipper": {"ceiling": "ceiling_db", "drive": "drive_db"},
    "stereo_width": {"stereo_width": "width"},
    "tape_warmth": {"tape_warmth": "warmth", "drive": "warmth"},
}


def _infer_name(chain: FXChain, processor: Any) -> str:
    mapping = {
        HighpassFilter: "highpass",
        LowpassFilter: "lowpass",
        PeakFilter: "peak_eq",
        LowShelfFilter: "low_shelf",
        HighShelfFilter: "high_shelf",
        Compressor: "compressor",
        NoiseGate: "noise_gate",
        BrickwallLimiter: "limiter",
        Chorus: "chorus",
        Delay: "delay",
        Reverb: "reverb",
        Distortion: "distortion",
        Gain: "gain",
        PitchShift: "pitch_shift",
        Phaser: "phaser",
    }
    for cls, name in mapping.items():
        if isinstance(processor, cls):
            return name
    nm = getattr(processor, "__name__", None)
    if nm and nm != "<lambda>":
        return str(nm)
    return type(processor).__name__


def _coerce_stage(
    chain: FXChain,
    stage: Any,
    *,
    enabled: bool | None = None,
    mix: float | None = None,
    name: str | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[FXStage, list[dict[str, Any]]]:
    """Coerce an FXStage, single-stage FXChain, Pedalboard plugin, or callable into an FXStage."""

    def _apply_params(slot: FXStage, updates: dict[str, Any]) -> None:
        if slot.method_name is not None or slot.is_plugin:
            for k, v in updates.items():
                slot.set_param(k, v)
        else:
            slot.params.update(updates)

    extra_mods: list[dict[str, Any]] = []
    if isinstance(stage, FXStage):
        slot = stage
        if enabled is not None:
            slot.enabled = bool(enabled)
        if mix is not None:
            slot.mix = float(np.clip(float(mix), 0.0, 1.0))
        if name is not None:
            slot.name = str(name)
        if params:
            _apply_params(slot, params)
        return slot, extra_mods
    if isinstance(stage, type(chain)):
        if len(stage._stages) != 1:
            raise ValueError(
                f"Expected a single-stage FXChain, got {len(stage._stages)} stages"
            )
        slot = stage._stages[0]
        if enabled is not None:
            slot.enabled = bool(enabled)
        if mix is not None:
            slot.mix = float(np.clip(float(mix), 0.0, 1.0))
        if name is not None:
            slot.name = str(name)
        if params:
            _apply_params(slot, params)
        for m in stage._param_modulations:
            m_stage = m.get("stage")
            if m_stage is slot or (isinstance(m_stage, int) and m_stage == 0):
                copied = dict(m)
                copied["stage"] = slot
                extra_mods.append(copied)
        return slot, extra_mods
    if hasattr(stage, "is_effect") or hasattr(stage, "is_instrument"):
        tmp = type(chain)()
        tmp.add_plugin(
            stage,
            enabled=True if enabled is None else bool(enabled),
            mix=1.0 if mix is None else float(np.clip(float(mix), 0.0, 1.0)),
            name=name,
        )
        slot = tmp._stages[0]
        if params:
            _apply_params(slot, params)
        return slot, extra_mods
    if callable(stage):
        tmp = type(chain)()
        tmp.add_stage(
            stage,
            enabled=True if enabled is None else bool(enabled),
            mix=1.0 if mix is None else float(np.clip(float(mix), 0.0, 1.0)),
            name=name,
            params=params,
        )
        return tmp._stages[0], extra_mods
    raise TypeError(
        f"Expected FXStage, single-stage FXChain, Pedalboard plugin, or callable; got {type(stage).__name__}"
    )
