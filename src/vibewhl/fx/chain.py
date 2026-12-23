"""Chainable studio FX wrapping Pedalboard and DawDreamer Faust DSP."""

from __future__ import annotations

import functools
import inspect
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from vibewhl.core.faust_util import acquire_faust_engine

if TYPE_CHECKING:
    from vibewhl.core.automation import AutomationLane
    from vibewhl.core.timeline import Timeline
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
    Pedalboard,
    Phaser,
    PitchShift,
    Reverb,
)

from vibewhl.core._chain_protocol import StageChainMixin
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.catalog import Param
from vibewhl.core.validation import ValidationIssue
from vibewhl.fx import effects as _ext_fx
from vibewhl.fx import racks as _racks
from vibewhl.fx._pedalboard import run_pedalboard
from vibewhl.fx.oversample import oversampled_process, validate_oversample
from vibewhl.fx.reverb import (
    analog_saturate,
    convolve_reverb,
    mono_below_hz,
    ping_pong_delay,
    validate_convolution_reverb_params,
    validate_shimmer_reverb_preset,
)
from vibewhl.fx.validation import (
    MAX_GAIN_DB,
    MAX_OVERSAMPLE,
    MAX_THRESHOLD_DB,
    MIN_GAIN_DB,
    MIN_OVERSAMPLE,
    MIN_THRESHOLD_DB,
    validate_bpm,
    validate_db,
    validate_drive_db,
    validate_finite,
    validate_hz,
    validate_int_range,
    validate_non_negative,
    validate_positive,
    validate_range,
    validate_ratio,
    validate_time,
)

_FAUST_DE_ESSER_DSP = """
declare name "deesser";
import("stdfaust.lib");

split_hz = hslider("split_hz", 4500.0, 2000.0, 10000.0, 10.0);
thresh   = hslider("thresh", -24.0, -60.0, 0.0, 0.5);
ratio    = hslider("ratio", 6.0, 1.0, 20.0, 0.1);
att      = hslider("attack", 0.002, 0.0005, 0.05, 0.0005);
rel      = hslider("release", 0.04, 0.005, 0.25, 0.005);

deess_ch(x) = x : fi.crossover2LR4(split_hz) : (_, compress_high) : +
with {
    compress_high(h) = h * (h : co.compression_gain_mono(ratio, thresh, att, rel));
};

process = deess_ch, deess_ch;
"""


def _run_faust_de_esser(
    buf: AudioBuffer,
    freq_hz: float,
    threshold_db: float,
    ratio: float,
    attack_ms: float,
    release_ms: float,
) -> AudioBuffer:
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    # Set crossover slightly below target sibilance frequency so target sits cleanly in high band.
    split_hz = float(np.clip(freq_hz * 0.65, 2000.0, 10000.0))

    params = {
        "split_hz": split_hz,
        "thresh": float(threshold_db),
        "ratio": float(ratio),
        "attack": float(attack_ms) / 1000.0,
        "release": float(release_ms) / 1000.0,
    }
    with acquire_faust_engine(
        _FAUST_DE_ESSER_DSP,
        sample_rate=SAMPLE_RATE,
        block_size=512,
        num_voices=0,
        playback_names=("in",),
        processor_name="deesser",
    ) as pooled:
        engine = pooled.engine
        deess = pooled.processor
        playback = pooled.set_playback_data("in", buf.data)

        for desc in pooled.params_desc:
            name = desc["name"]
            for key, val in params.items():
                if name.endswith(f"/{key}"):
                    deess.set_parameter(name, val)

        engine.load_graph([(playback, []), (deess, ["in"])])
        engine.render(buf.duration_seconds)
        out = engine.get_audio().astype(np.float32)
    return AudioBuffer(out).pad_or_trim(buf.num_samples)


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
    stream_safe: bool = False

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.mix = float(self.mix)
        self.stream_safe = bool(self.stream_safe)
        if not self.name:
            self.name = "stage"

    def reset(self) -> None:
        """Clear internal DSP state for Pedalboard plugin stages."""
        if self.is_plugin and hasattr(self.processor, "reset"):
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
        out = self.processor(buf)
        if not isinstance(out, AudioBuffer):
            out = AudioBuffer.from_array(np.asarray(out))
        # Callable stages may legitimately EXTEND length (reverb/delay tails);
        # length preservation is the chain mixer's job (see process()).
        return out

    def process(self, buf: AudioBuffer, *, reset: bool = True) -> AudioBuffer:
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self.enabled or self.mix <= 0.0:
            return AudioBuffer(buf.data.copy())
        wet = self.process_wet(buf, reset=reset)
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

    def _validate_lambda_stage_params(self, location: str) -> list[ValidationIssue]:
        """Validate built-in lambda-wrapped stages whose builders defer domain checks."""
        issues: list[ValidationIssue] = []
        method = self.method_name
        p = self.params

        if method == "haas_delay":
            try:
                _racks._validate_haas_delay_params(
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
                _racks._validate_multiband_imager_params(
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
        elif method == "channel_utility":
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
                    _build_method_processor(self.method_name, dict(self.params))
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

    def validate(self, *, location: str = "parallel") -> list[ValidationIssue]:
        """Preflight-validate parallel branch chains, weights, and mix without DSP."""
        issues: list[ValidationIssue] = []
        if not self.chains:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="empty_parallel_chains",
                    location=f"{location}.chains",
                    message="ParallelFX requires at least one chain/branch.",
                    hint="Pass a non-empty sequence of FXChain, callable, or None branches.",
                )
            )
        if len(self.weights) != len(self.chains):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_parallel_weights",
                    location=f"{location}.weights",
                    message=(
                        f"ParallelFX: expected {len(self.chains)} weights, "
                        f"got {len(self.weights)}."
                    ),
                    hint=f"Provide {len(self.chains)} finite branch weights.",
                )
            )
        for idx, w in enumerate(self.weights):
            if (
                isinstance(w, bool)
                or not isinstance(w, (int, float, np.floating))
                or not np.isfinite(float(w))
            ):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_parallel_weight",
                        location=f"{location}.weights[{idx}]",
                        message=f"ParallelFX weight[{idx}] must be a finite number, got {w!r}.",
                        hint="Set branch weights to finite floats.",
                    )
                )
        if (
            isinstance(self.mix, bool)
            or not isinstance(self.mix, (int, float, np.floating))
            or not np.isfinite(float(self.mix))
            or not (0.0 <= float(self.mix) <= 1.0)
        ):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_parallel_mix",
                    location=f"{location}.mix",
                    message=f"ParallelFX mix must be a finite number in [0.0, 1.0], got {self.mix!r}.",
                    hint="Set mix to a float between 0.0 and 1.0.",
                )
            )
        for idx, branch in enumerate(self.chains):
            issues.extend(_racks._validate_branch(branch, f"{location}.chains[{idx}]"))
        return issues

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

    def inspect(self) -> dict[str, Any]:
        """Return structured read-only parallel rack settings and serialized branches."""
        return {
            "type": "ParallelFX",
            "enabled": bool(self.enabled),
            "mix": float(self.mix),
            "weights": [float(w) for w in self.weights],
            "branches": [
                {
                    "index": idx,
                    "weight": float(w),
                    **_racks._serialize_fx_branch(branch),
                }
                for idx, (branch, w) in enumerate(zip(self.chains, self.weights, strict=True))
            ],
        }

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


@dataclass(frozen=True)
class FXStageDescriptor:
    """Declarative metadata and processor factory for one registered FXChain stage."""

    name: str
    factory: Callable[[dict[str, Any]], tuple[Any, bool]]
    defaults: dict[str, Any] = field(default_factory=dict)
    param_ranges: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    param_aliases: dict[str, str] = field(default_factory=dict)
    category: str = "utility"
    tags: tuple[str, ...] = ()
    description: str = ""
    presets: tuple[str, ...] = ()
    has_internal_mix: bool = False
    supports_sidechain_context: bool = False
    sidechain_param: str | None = None
    stream_safe: bool = False

    def build_processor(self, params: dict[str, Any]) -> tuple[Any, bool]:
        """Build ``(processor, is_plugin)`` from ``defaults`` overlaid with ``params``."""
        merged = dict(self.defaults)
        merged.update(params)
        return self.factory(merged)


FX_STAGE_REGISTRY: dict[str, FXStageDescriptor] = {}


def register_fx_stage(descriptor: FXStageDescriptor) -> FXStageDescriptor:
    """Register a declarative :class:`FXStageDescriptor` in ``FX_STAGE_REGISTRY``."""
    FX_STAGE_REGISTRY[descriptor.name] = descriptor
    return descriptor


class FXChain(StageChainMixin[FXStage]):
    """Fluent, ordered studio FX chain operating on canonical AudioBuffers."""

    def __init__(self) -> None:
        # ``_stages`` contains FXStage wrappers around plugins/callables.
        self._stages: list[FXStage] = []
        self._param_modulations: list[dict[str, Any]] = []

    @classmethod
    def stage_method_names(cls) -> frozenset[str]:
        """Return the read-only allowlist of public FX stage method names."""
        return ALLOWED_PRESET_STAGES

    def validate(self, *, location: str = "fx") -> list[ValidationIssue]:
        """Preflight-validate all stages and nested racks without running DSP."""
        issues: list[ValidationIssue] = []
        for idx, stage in enumerate(self._stages):
            if not isinstance(stage, FXStage):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_fx_stage",
                        location=f"{location}.stages[{idx}]",
                        message=(
                            f"FXChain stage[{idx}] must be an FXStage, "
                            f"got {type(stage).__name__}."
                        ),
                        hint="Add stages via FXChain fluent methods, add_plugin(), or add_stage().",
                    )
                )
                continue
            issues.extend(stage.validate(location=f"{location}.stages[{idx}]({stage.name})"))
        return issues
    def _infer_name(self, processor: Any) -> str:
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

    def add_plugin(
        self,
        plugin: Any,
        *,
        enabled: bool = True,
        mix: float = 1.0,
        name: str | None = None,
    ) -> FXChain:
        params: dict[str, Any] = {}
        for attr in dir(plugin):
            if attr.startswith("_") or attr in ("is_effect", "is_instrument"):
                continue
            try:
                value = getattr(plugin, attr)
            except Exception:  # noqa: BLE001 - properties may raise on probe
                value = None
            if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
                params[attr] = float(value)
        self._stages.append(
            FXStage(
                processor=plugin,
                is_plugin=True,
                name=name or self._infer_name(plugin),
                enabled=enabled,
                mix=mix,
                params=params,
                plugin_config=_capture_plugin_config(plugin),
            )
        )
        return self

    def add_stage(
        self,
        fn: Callable[[AudioBuffer], AudioBuffer],
        *,
        enabled: bool = True,
        mix: float = 1.0,
        name: str | None = None,
        params: dict[str, Any] | None = None,
        stream_safe: bool = False,
    ) -> FXChain:
        self._stages.append(
            FXStage(
                processor=fn,
                is_plugin=False,
                name=name or getattr(fn, "__name__", type(fn).__name__),
                enabled=enabled,
                mix=mix,
                params=dict(params or {}),
                stream_safe=stream_safe,
            )
        )
        return self

    def _resolve_stage_index(self, stage: int | str | FXStage) -> int:
        if isinstance(stage, FXStage):
            for i, st in enumerate(self._stages):
                if st is stage:
                    return i
            raise IndexError("FXStage does not belong to this FXChain")
        if isinstance(stage, (int, np.integer)):
            idx = int(stage)
            if idx < 0:
                idx += len(self._stages)
            if not (0 <= idx < len(self._stages)):
                raise IndexError(f"FXChain stage index {stage} out of range (len={len(self._stages)})")
            return idx
        key = str(stage)
        if key.isdigit():
            return self._resolve_stage_index(int(key))
        key = key.removeprefix("fx:")
        key = key.removeprefix("fx.")
        for i, st in enumerate(self._stages):
            if st.name == key or st.method_name == key:
                return i
        raise KeyError(
            f"FXChain has no stage named '{stage}'. Available: "
            + ", ".join(f"{i}:{st.name}" for i, st in enumerate(self._stages))
        )

    def get_stage(self, stage: int | str | FXStage) -> FXStage:
        return self._stages[self._resolve_stage_index(stage)]

    def _coerce_stage(
        self,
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
        if isinstance(stage, FXChain):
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
            tmp = FXChain()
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
            tmp = FXChain()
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

    def remove_stage(self, stage: int | str | FXStage) -> FXStage:
        """Remove and return a stage, pruning any parameter modulations bound to it."""
        idx = self._resolve_stage_index(stage)
        removed = self._stages.pop(idx)
        updated_mods: list[dict[str, Any]] = []
        for m in self._param_modulations:
            m_stage = m.get("stage")
            if isinstance(m_stage, FXStage):
                if m_stage is removed:
                    continue
                updated_mods.append(m)
            else:
                mod_idx = int(m_stage)  # type: ignore[arg-type]
                if mod_idx == idx:
                    continue
                if mod_idx > idx:
                    m["stage"] = mod_idx - 1
                updated_mods.append(m)
        self._param_modulations = updated_mods
        return removed

    def replace_stage(
        self,
        stage: int | str | FXStage,
        new_stage: Any,
        *,
        enabled: bool | None = None,
        mix: float | None = None,
        name: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> FXStage:
        """Replace an existing stage in place, pruning modulations bound to the old stage."""
        idx = self._resolve_stage_index(stage)
        old_stage = self._stages[idx]
        replacement, extra_mods = self._coerce_stage(
            new_stage, enabled=enabled, mix=mix, name=name, params=params
        )
        self._stages[idx] = replacement
        self._param_modulations = [
            m
            for m in self._param_modulations
            if m.get("stage") is not old_stage
            and not (isinstance(m.get("stage"), int) and int(m["stage"]) == idx)
        ]
        if extra_mods:
            self._param_modulations.extend(extra_mods)
        return replacement

    def insert_stage(
        self,
        index: int,
        stage: Any,
        *,
        enabled: bool | None = None,
        mix: float | None = None,
        name: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> FXChain:
        """Insert a stage at `index`, preserving modulations on all existing stages."""
        slot, extra_mods = self._coerce_stage(
            stage, enabled=enabled, mix=mix, name=name, params=params
        )
        self._stages.insert(int(index), slot)
        if extra_mods:
            self._param_modulations.extend(extra_mods)
        return self

    def move_stage(self, stage: int | str | FXStage, to_index: int) -> FXChain:
        """Move `stage` to `to_index`, keeping all parameter modulations bound to their stages."""
        from_idx = self._resolve_stage_index(stage)
        if isinstance(to_index, bool) or not isinstance(to_index, (int, np.integer)):
            raise TypeError(
                f"FXChain.move_stage to_index must be an int, got {type(to_index).__name__}"
            )
        dest = int(to_index)
        if dest < 0:
            dest += len(self._stages)
        if not (0 <= dest < len(self._stages)):
            raise IndexError(
                f"FXChain target index {to_index} out of range (len={len(self._stages)})"
            )
        if dest == from_idx:
            return self
        slot = self._stages.pop(from_idx)
        self._stages.insert(dest, slot)
        for entry in self._param_modulations:
            m_stage = entry.get("stage")
            if isinstance(m_stage, FXStage):
                continue
            mod_idx = int(m_stage)  # type: ignore[arg-type]
            if mod_idx == from_idx:
                entry["stage"] = dest
            elif from_idx < dest and from_idx < mod_idx <= dest:
                entry["stage"] = mod_idx - 1
            elif dest < from_idx and dest <= mod_idx < from_idx:
                entry["stage"] = mod_idx + 1
        return self

    def clear_stages(self) -> FXChain:
        """Remove all stages and all attached parameter modulations."""
        self._stages.clear()
        self._param_modulations.clear()
        return self

    def remove_modulation(
        self,
        stage: int | str | FXStage | None = None,
        param: str | None = None,
    ) -> list[dict[str, Any]]:
        """Remove parameter modulations matching `stage` (and optional `param`); returns removed entries."""
        target_stage = self.get_stage(stage) if stage is not None else None
        removed: list[dict[str, Any]] = []
        kept: list[dict[str, Any]] = []
        for entry in self._param_modulations:
            entry_stage = entry.get("stage")
            if isinstance(entry_stage, int) and 0 <= entry_stage < len(self._stages):
                entry_stage = self._stages[entry_stage]
            if target_stage is not None and entry_stage is not target_stage:
                kept.append(entry)
                continue
            if param is not None:
                canon = (
                    entry_stage.param_name(str(param))
                    if isinstance(entry_stage, FXStage)
                    else str(param)
                )
                if entry.get("param") != canon and entry.get("param") != str(param):
                    kept.append(entry)
                    continue
            removed.append(entry)
        self._param_modulations = kept
        return removed

    # Fluent/imperative per-slot controls (multiple intuitive spellings).
    def set_stage(
        self,
        stage: int | str | FXStage,
        *,
        enabled: bool | None = None,
        mix: float | None = None,
        params: dict[str, float] | None = None,
    ) -> FXChain:
        slot = self.get_stage(stage)
        if enabled is not None:
            slot.enabled = bool(enabled)
        if mix is not None:
            slot.mix = float(np.clip(float(mix), 0.0, 1.0))
        if params:
            for key, value in params.items():
                slot.set_param(key, value)
        return self

    def set_mix(self, stage: int | str | FXStage, mix: float) -> FXChain:
        self.get_stage(stage).mix = float(np.clip(float(mix), 0.0, 1.0))
        return self

    def reorder_stage(self, stage: int | str | FXStage, new_index: int) -> FXChain:
        """Move a stage to ``new_index``, preserving parameter modulations."""
        return self.move_stage(stage, new_index)

    def set_stage_enabled(self, stage: int | str | FXStage, enabled: bool) -> FXChain:
        warnings.warn(
            "FXChain.set_stage_enabled() is deprecated; use FXChain.set_enabled() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.set_enabled(stage, enabled)

    def set_stage_mix(self, stage: int | str | FXStage, mix: float) -> FXChain:
        warnings.warn(
            "FXChain.set_stage_mix() is deprecated; use FXChain.set_mix() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.set_mix(stage, mix)

    def configure_stage(
        self,
        stage: int | str | FXStage,
        *,
        enabled: bool | None = None,
        mix: float | None = None,
        params: dict[str, float] | None = None,
    ) -> FXChain:
        warnings.warn(
            "FXChain.configure_stage() is deprecated; use FXChain.set_stage() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.set_stage(stage, enabled=enabled, mix=mix, params=params)

    def modulate_param(
        self,
        stage: int | str | FXStage,
        param: str,
        source: Any,
        *,
        depth: float = 1.0,
        base: float | None = None,
        mode: Literal["add", "replace", "multiply"] = "add",
        timeline: Timeline | None = None,
        trigger: AudioBuffer | None = None,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> FXChain:
        """Attach an inline parameter source (LFO/Modulator/AutomationLane) to a stage."""
        idx = self._resolve_stage_index(stage)
        if mode not in ("add", "replace", "multiply"):
            raise ValueError(f"Unknown parameter modulation mode '{mode}'. Valid: add, replace, multiply")
        slot = self._stages[idx]
        canon = slot.param_name(str(param))
        try:
            slot.get_param(canon)
        except (KeyError, TypeError, ValueError) as exc:
            avail = ", ".join(slot.params) or "(none)"
            raise KeyError(
                f"FX stage {idx}:{slot.name} has no numeric parameter '{param}'. Available: {avail}"
            ) from exc
        self._param_modulations.append(
            {
                "stage": slot,
                "param": canon,
                "source": source,
                "depth": float(depth),
                "base": None if base is None else float(base),
                "mode": mode,
                "timeline": timeline,
                "trigger": trigger,
                "min_value": min_value,
                "max_value": max_value,
            }
        )
        return self

    def modulate(
        self,
        stage: int | str | FXStage,
        param: str,
        source: Any,
        *,
        depth: float = 1.0,
        base: float | None = None,
        mode: Literal["add", "replace", "multiply"] = "add",
        timeline: Timeline | None = None,
        trigger: AudioBuffer | None = None,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> FXChain:
        warnings.warn(
            "FXChain.modulate() is deprecated; use FXChain.modulate_param() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.modulate_param(
            stage,
            param,
            source,
            depth=depth,
            base=base,
            mode=mode,
            timeline=timeline,
            trigger=trigger,
            min_value=min_value,
            max_value=max_value,
        )

    def add_param_modulation(
        self,
        stage: int | str | FXStage,
        param: str,
        source: Any,
        *,
        depth: float = 1.0,
        base: float | None = None,
        mode: Literal["add", "replace", "multiply"] = "add",
        timeline: Timeline | None = None,
        trigger: AudioBuffer | None = None,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> FXChain:
        warnings.warn(
            "FXChain.add_param_modulation() is deprecated; use FXChain.modulate_param() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.modulate_param(
            stage,
            param,
            source,
            depth=depth,
            base=base,
            mode=mode,
            timeline=timeline,
            trigger=trigger,
            min_value=min_value,
            max_value=max_value,
        )

    def automate_param(
        self,
        stage: int | str | FXStage,
        param: str,
        source: Any,
        *,
        depth: float = 1.0,
        base: float | None = None,
        mode: Literal["add", "replace", "multiply"] = "add",
        timeline: Timeline | None = None,
        trigger: AudioBuffer | None = None,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> FXChain:
        warnings.warn(
            "FXChain.automate_param() is deprecated; use FXChain.modulate_param() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.modulate_param(
            stage,
            param,
            source,
            depth=depth,
            base=base,
            mode=mode,
            timeline=timeline,
            trigger=trigger,
            min_value=min_value,
            max_value=max_value,
        )

    def _add_parallel_stage(
        self,
        chains: Sequence[FXChain | Callable[[AudioBuffer], AudioBuffer] | None] | None,
        weights: Sequence[float] | None = None,
        *,
        enabled: bool = True,
        mix: float = 1.0,
    ) -> FXChain:
        if chains is None:
            raise ValueError("FXChain.parallel() requires chains=[...]")
        container = ParallelFX(chains, weights, enabled=True, mix=1.0)
        self._stages.append(
            FXStage(
                processor=container,
                is_plugin=False,
                name="parallel",
                enabled=enabled,
                mix=mix,
                method_name="parallel",
                params={"chains": list(chains), "weights": container.weights},
            )
        )
        return self

    def _add_frequency_split_stage(
        self,
        crossovers: Sequence[float],
        chains: Sequence[FXChain | Callable[[AudioBuffer], AudioBuffer] | None] | None = None,
        *,
        weights: Sequence[float] | None = None,
        mutes: Sequence[bool] | None = None,
        solos: Sequence[bool] | None = None,
        linear_phase: bool = False,
        width_oct: float = 0.22,
        enabled: bool = True,
        mix: float = 1.0,
        stage_mix: float | None = None,
    ) -> FXChain:
        container = _racks.FrequencySplitFX(
            crossovers,
            chains,
            weights=weights,
            mutes=mutes,
            solos=solos,
            linear_phase=linear_phase,
            width_oct=width_oct,
            enabled=True,
            mix=1.0,
        )
        effective_mix = float(mix) if stage_mix is None else float(stage_mix)
        self._stages.append(
            FXStage(
                processor=container,
                is_plugin=False,
                name="frequency_split",
                enabled=enabled,
                mix=effective_mix,
                method_name="frequency_split",
                params={
                    "crossovers": list(container.crossovers),
                    "chains": list(container.chains),
                    "weights": list(container.weights),
                    "mutes": list(container.mutes),
                    "solos": list(container.solos),
                    "linear_phase": container.linear_phase,
                    "width_oct": container.width_oct,
                },
            )
        )
        return self

    def _add_mid_side_stage(
        self,
        mid_chain: FXChain | Callable[[AudioBuffer], AudioBuffer] | None = None,
        side_chain: FXChain | Callable[[AudioBuffer], AudioBuffer] | None = None,
        *,
        mid_gain_db: float = 0.0,
        side_gain_db: float = 0.0,
        enabled: bool = True,
        mix: float = 1.0,
        stage_mix: float | None = None,
    ) -> FXChain:
        container = _racks.MidSideFX(
            mid_chain,
            side_chain,
            mid_gain_db=mid_gain_db,
            side_gain_db=side_gain_db,
            enabled=True,
            mix=1.0,
        )
        effective_mix = float(mix) if stage_mix is None else float(stage_mix)
        self._stages.append(
            FXStage(
                processor=container,
                is_plugin=False,
                name="mid_side",
                enabled=enabled,
                mix=effective_mix,
                method_name="mid_side",
                params={
                    "mid_chain": container.mid_chain,
                    "side_chain": container.side_chain,
                    "mid_gain_db": container.mid_gain_db,
                    "side_gain_db": container.side_gain_db,
                },
            )
        )
        return self

    def highpass(
        self,
        cutoff_hz: Annotated[
            float, Param(min=0.0, unit="Hz", description="High-pass filter cutoff frequency")
        ] = 80.0,
    ) -> FXChain:
        """Apply a Pedalboard high-pass filter removing frequencies below `cutoff_hz`."""
        cutoff_hz = validate_hz("cutoff_hz", cutoff_hz)
        return self.add_plugin(HighpassFilter(cutoff_frequency_hz=cutoff_hz))

    def lowpass(
        self,
        cutoff_hz: Annotated[
            float, Param(min=0.0, unit="Hz", description="Low-pass filter cutoff frequency")
        ] = 16000.0,
    ) -> FXChain:
        """Apply a Pedalboard low-pass filter removing frequencies above `cutoff_hz`."""
        cutoff_hz = validate_hz("cutoff_hz", cutoff_hz)
        return self.add_plugin(LowpassFilter(cutoff_frequency_hz=cutoff_hz))

    def peak_eq(
        self,
        cutoff_hz: Annotated[
            float, Param(min=0.0, unit="Hz", description="Center frequency of the peaking EQ band")
        ],
        gain_db: Annotated[
            float, Param(unit="dB", description="Boost or cut gain at the center frequency")
        ],
        q: Annotated[
            float, Param(min=0.0, unit="Q", description="Filter quality factor (> 0)")
        ] = 1.0,
    ) -> FXChain:
        """Apply a Pedalboard parametric peaking EQ bell filter."""
        cutoff_hz = validate_hz("cutoff_hz", cutoff_hz)
        gain_db = validate_db("gain_db", gain_db)
        q = validate_positive("q", q)
        return self.add_plugin(PeakFilter(cutoff_frequency_hz=cutoff_hz, gain_db=gain_db, q=q))

    def low_shelf(
        self,
        cutoff_hz: Annotated[
            float, Param(min=0.0, unit="Hz", description="Low-shelf corner frequency")
        ],
        gain_db: Annotated[
            float, Param(unit="dB", description="Low-shelf boost or cut gain")
        ],
        q: Annotated[
            float, Param(min=0.0, unit="Q", description="Filter quality factor (> 0)")
        ] = 0.707,
    ) -> FXChain:
        """Apply a Pedalboard low-shelf EQ filter boosting or cutting lows."""
        cutoff_hz = validate_hz("cutoff_hz", cutoff_hz)
        gain_db = validate_db("gain_db", gain_db)
        q = validate_positive("q", q)
        return self.add_plugin(LowShelfFilter(cutoff_frequency_hz=cutoff_hz, gain_db=gain_db, q=q))

    def high_shelf(
        self,
        cutoff_hz: Annotated[
            float, Param(min=0.0, unit="Hz", description="High-shelf corner frequency")
        ],
        gain_db: Annotated[
            float, Param(unit="dB", description="High-shelf boost or cut gain")
        ],
        q: Annotated[
            float, Param(min=0.0, unit="Q", description="Filter quality factor (> 0)")
        ] = 0.707,
    ) -> FXChain:
        """Apply a Pedalboard high-shelf EQ filter boosting or cutting highs."""
        cutoff_hz = validate_hz("cutoff_hz", cutoff_hz)
        gain_db = validate_db("gain_db", gain_db)
        q = validate_positive("q", q)
        return self.add_plugin(HighShelfFilter(cutoff_frequency_hz=cutoff_hz, gain_db=gain_db, q=q))

    def compressor(
        self,
        threshold_db: Annotated[
            float, Param(unit="dB", description="Compression threshold level")
        ] = -18.0,
        ratio: Annotated[
            float, Param(min=1.0, unit="ratio", description="Compression ratio (>= 1.0)")
        ] = 3.5,
        attack_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Compressor attack time")
        ] = 8.0,
        release_ms: Annotated[
            float, Param(min=0.0, unit="ms", description="Compressor release time")
        ] = 90.0,
    ) -> FXChain:
        """Apply a Pedalboard dynamic range compressor."""
        threshold_db = validate_db(
            "threshold_db", threshold_db, min_db=MIN_THRESHOLD_DB, max_db=MAX_THRESHOLD_DB
        )
        ratio = validate_ratio("ratio", ratio)
        attack_ms = validate_time("attack_ms", attack_ms, allow_zero=False, unit="ms")
        release_ms = validate_time("release_ms", release_ms, allow_zero=False, unit="ms")
        return self.add_plugin(
            Compressor(
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
            )
        )

    def noise_gate(
        self,
        threshold_db: float = -40.0,
        ratio: float = 10.0,
        attack_ms: float = 1.0,
        release_ms: float = 100.0,
    ) -> FXChain:
        """Pedalboard NoiseGate attenuating signal segments below ``threshold_db``."""
        return self.add_plugin(
            NoiseGate(
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
            )
        )

    def limiter(
        self,
        ceiling_db: float = -1.0,
        release_ms: float = 100.0,
        lookahead_ms: float = 5.0,
        true_peak: bool = True,
    ) -> FXChain:
        """Pedalboard BrickwallLimiter enforcing a peak or true-peak ceiling."""
        return self.add_plugin(
            BrickwallLimiter(
                ceiling_db=ceiling_db,
                release_ms=release_ms,
                lookahead_ms=lookahead_ms,
                true_peak=true_peak,
            )
        )

    def clipper(
        self,
        ceiling_db: float = -1.0,
        drive_db: float = 0.0,
        oversample: int = 4,
        mix: float = 1.0,
    ) -> FXChain:
        """Oversampled tanh soft clipper backed by :func:`vibewhl.fx.effects.soft_clipper`."""
        _ext_fx._validate_soft_clipper_params(
            ceiling_db=ceiling_db,
            drive_db=drive_db,
            oversample=oversample,
            mix=mix,
        )
        return self.add_stage(
            lambda b: _ext_fx.soft_clipper(
                b,
                ceiling_db=ceiling_db,
                drive_db=drive_db,
                oversample=oversample,
                mix=mix,
            )
        )

    def multiband_compressor(
        self,
        crossover_hz: Sequence[float] = (200.0, 4000.0),
        *,
        bands: Sequence[_ext_fx.MultibandBand | Mapping[str, Any]] | None = None,
        threshold_db: float | Sequence[float] = -18.0,
        ratio: float | Sequence[float] = 2.0,
        attack_ms: float | Sequence[float] = 10.0,
        release_ms: float | Sequence[float] = 100.0,
        makeup_db: float | Sequence[float] = 0.0,
        bypass: bool | Sequence[bool] = False,
        mix: float = 1.0,
    ) -> FXChain:
        """Parametric 2-to-4-band LR4 multiband compressor with per-band controls."""
        _ext_fx._resolve_mbc_config(
            crossover_hz=crossover_hz,
            bands=bands,
            threshold_db=threshold_db,
            ratio=ratio,
            attack_ms=attack_ms,
            release_ms=release_ms,
            makeup_db=makeup_db,
            bypass=bypass,
            mix=mix,
        )
        return self.add_stage(
            lambda b: _ext_fx.multiband_compressor(
                b,
                crossover_hz=crossover_hz,
                bands=bands,
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
                makeup_db=makeup_db,
                bypass=bypass,
                mix=mix,
            )
        )

    def chorus(
        self,
        rate_hz: Annotated[
            float, Param(min=0.0, max=100.0, unit="Hz", description="Chorus LFO modulation rate")
        ] = 1.0,
        depth: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Chorus modulation depth")
        ] = 0.2,
        mix: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet chorus mix")
        ] = 0.2,
    ) -> FXChain:
        """Apply a Pedalboard stereo chorus modulation effect."""
        rate_hz = validate_hz("rate_hz", rate_hz, allow_zero=True)
        depth = validate_range("depth", depth, min_value=0.0, max_value=1.0)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_plugin(Chorus(rate_hz=rate_hz, depth=depth, mix=mix))

    def delay(
        self,
        delay_seconds: Annotated[
            float, Param(min=0.0, max=30.0, unit="s", description="Delay time in seconds")
        ] = 0.25,
        feedback: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Delay feedback amount")
        ] = 0.25,
        mix: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet delay mix")
        ] = 0.15,
    ) -> FXChain:
        """Apply a Pedalboard stereo feedback delay line."""
        delay_seconds = validate_time("delay_seconds", delay_seconds, allow_zero=True, unit="s")
        feedback = validate_range("feedback", feedback, min_value=0.0, max_value=1.0)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_plugin(Delay(delay_seconds=delay_seconds, feedback=feedback, mix=mix))

    def reverb(
        self,
        room_size: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Virtual room size")
        ] = 0.5,
        damping: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="High-frequency tail damping")
        ] = 0.5,
        wet_level: Annotated[
            float | None, Param(min=0.0, max=1.0, unit="ratio", description="Wet reverb signal level")
        ] = None,
        dry_level: Annotated[
            float | None, Param(min=0.0, max=1.0, unit="ratio", description="Dry pass-through signal level")
        ] = None,
        width: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Stereo reverb width")
        ] = 1.0,
        *,
        mix: Annotated[
            float | None, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet reverb mix")
        ] = None,
    ) -> FXChain:
        """Apply a Pedalboard algorithmic Freeverb stereo reverb."""
        room_size = validate_range("room_size", room_size, min_value=0.0, max_value=1.0)
        damping = validate_range("damping", damping, min_value=0.0, max_value=1.0)
        width = validate_range("width", width, min_value=0.0, max_value=1.0)
        if mix is not None:
            if wet_level is not None or dry_level is not None:
                raise ValueError(
                    "FXChain.reverb: cannot specify both 'mix' and legacy 'wet_level'/'dry_level' parameters"
                )
            m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
            eff_wet = m
            eff_dry = 1.0 - m
        else:
            eff_wet = 0.25 if wet_level is None else validate_range(
                "wet_level", wet_level, min_value=0.0, max_value=1.0
            )
            eff_dry = 0.85 if dry_level is None else validate_range(
                "dry_level", dry_level, min_value=0.0, max_value=1.0
            )
        return self.add_plugin(
            Reverb(
                room_size=room_size,
                damping=damping,
                wet_level=eff_wet,
                dry_level=eff_dry,
                width=width,
            )
        )

    def distortion(
        self,
        drive_db: Annotated[
            float, Param(unit="dB", description="Input drive gain into hyperbolic tangent waveshaper")
        ] = 12.0,
    ) -> FXChain:
        """Apply oversampled tanh waveshaping distortion."""
        drive_db = validate_drive_db("drive_db", drive_db)
        lin_gain = float(10.0 ** (drive_db / 20.0))
        os_factor = 8 if drive_db > 15.0 else 4

        def _process_distortion(buf: AudioBuffer) -> AudioBuffer:
            if buf.num_samples == 0:
                return AudioBuffer.silence(0)
            wet = oversampled_process(
                buf.data.astype(np.float64),
                lambda sig: np.tanh(sig * lin_gain),
                oversample=os_factor,
            )
            return AudioBuffer(wet.astype(np.float32))

        return self.add_stage(_process_distortion, name="distortion")

    def gain(
        self,
        gain_db: Annotated[
            float, Param(unit="dB", description="Output gain adjustment")
        ] = 0.0,
    ) -> FXChain:
        """Apply linear Pedalboard output gain in decibels."""
        gain_db = validate_db("gain_db", gain_db, min_db=MIN_GAIN_DB, max_db=MAX_GAIN_DB)
        return self.add_plugin(Gain(gain_db=gain_db))

    def pitch_shift(
        self,
        semitones: Annotated[
            float, Param(min=-72.0, max=72.0, unit="semitones", description="Pitch shift amount")
        ] = 0.0,
        *,
        formant_shift: Annotated[
            float | None,
            Param(
                min=-24.0,
                max=24.0,
                unit="semitones",
                description="Optional formant shift in semitones (0.0 preserves original formants)",
            ),
        ] = None,
        algorithm: Annotated[
            str,
            Param(
                description="Pitch-shift engine: 'pedalboard' (default), 'complex', 'tones', or 'beats'"
            ),
        ] = "pedalboard",
    ) -> FXChain:
        """Shift audio pitch in semitones with optional formant preservation and algorithm selection."""
        semitones = validate_range(
            "semitones", semitones, min_value=-72.0, max_value=72.0, unit="semitones"
        )
        algo = str(algorithm).strip().lower()
        valid_algos = ("pedalboard", "complex", "tones", "beats", "elastic")
        if algo not in valid_algos:
            raise ValueError(
                f"Unknown pitch_shift algorithm {algorithm!r}; expected one of: {', '.join(valid_algos)}"
            )
        if formant_shift is not None:
            formant_shift = validate_range(
                "formant_shift",
                formant_shift,
                min_value=-24.0,
                max_value=24.0,
                unit="semitones",
            )
        if algo == "pedalboard" and formant_shift is None:
            return self.add_plugin(PitchShift(semitones=semitones))

        warp_mode = "complex" if algo in ("pedalboard", "elastic") else algo

        def _elastic_pitch_shift(buf: AudioBuffer) -> AudioBuffer:
            from vibewhl.core.warp import pitch_shift_buffer

            return pitch_shift_buffer(
                buf,
                semitones,
                formant_shift=formant_shift,
                warp_mode=warp_mode,
            )

        return self.add_stage(_elastic_pitch_shift, name="pitch_shift")

    def de_esser(
        self,
        freq_hz: Annotated[
            float, Param(min=2000.0, max=10000.0, unit="Hz", description="Sibilance band split frequency")
        ] = 6500.0,
        threshold_db: Annotated[
            float, Param(min=-60.0, max=0.0, unit="dB", description="De-esser detection threshold")
        ] = -24.0,
        ratio: Annotated[
            float, Param(min=1.0, max=20.0, unit="ratio", description="Sibilance attenuation ratio")
        ] = 6.0,
        attack_ms: Annotated[
            float, Param(min=0.1, max=50.0, unit="ms", description="De-esser attack time")
        ] = 2.0,
        release_ms: Annotated[
            float, Param(min=5.0, max=500.0, unit="ms", description="De-esser release time")
        ] = 40.0,
    ) -> FXChain:
        """Split-band Faust de-esser attenuating sibilance while preserving low/mid body."""
        freq_hz = validate_hz("freq_hz", freq_hz)
        threshold_db = validate_db(
            "threshold_db", threshold_db, min_db=MIN_THRESHOLD_DB, max_db=MAX_THRESHOLD_DB
        )
        ratio = validate_ratio("ratio", ratio)
        attack_ms = validate_time("attack_ms", attack_ms, allow_zero=False, unit="ms")
        release_ms = validate_time("release_ms", release_ms, allow_zero=False, unit="ms")
        return self.add_stage(
            lambda b: _run_faust_de_esser(
                b,
                freq_hz=freq_hz,
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
            )
        )

    def convolution_reverb(
        self,
        preset: str = "concert_hall",
        *,
        wet: Annotated[float | None, Param(min=0.0, unit="ratio", description="Wet reverb send level")] = None,
        dry: Annotated[float | None, Param(min=0.0, unit="ratio", description="Dry signal level")] = None,
        mix: Annotated[float | None, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix blend")] = None,
        rt60_sec: Annotated[
            float | None, Param(min=0.05, unit="s", description="Optional reverb decay time (RT60)")
        ] = None,
        pre_delay_ms: Annotated[
            float | None, Param(min=0.0, unit="ms", description="Optional pre-delay before wet onset")
        ] = None,
        hp_hz: Annotated[
            float, Param(min=20.0, max=21600.0, unit="Hz", description="Wet-return high-pass frequency")
        ] = 250.0,
        lp_hz: Annotated[
            float, Param(min=20.0, max=21600.0, unit="Hz", description="Wet-return low-pass frequency")
        ] = 7500.0,
        ir_path: str | Path | None = None,
        ir_name: str | None = None,
        true_stereo: bool = True,
        preserve_tail: bool = False,
        tail_sec: float | None = None,
    ) -> FXChain:
        """True stereo convolution reverb with Abbey Road wet-return filtering."""
        if mix is not None and (wet is not None or dry is not None):
            raise ValueError(
                "FXChain.convolution_reverb: cannot specify both 'mix' and legacy 'wet'/'dry' parameters"
            )
        hp_hz = validate_hz("hp_hz", hp_hz, allow_zero=True)
        lp_hz = validate_hz("lp_hz", lp_hz, allow_zero=False)
        if wet is not None:
            wet = validate_finite("wet", wet)
        if dry is not None:
            dry = validate_finite("dry", dry)
        if mix is not None:
            mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        if rt60_sec is not None:
            rt60_sec = validate_time("rt60_sec", rt60_sec, allow_zero=False, unit="s")
        if pre_delay_ms is not None:
            pre_delay_ms = validate_time("pre_delay_ms", pre_delay_ms, allow_zero=True, unit="ms")
        if tail_sec is not None:
            val = float(tail_sec)
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"tail_sec must be a non-negative finite duration in seconds; got {tail_sec}")
        validate_convolution_reverb_params(
            preset=preset,
            rt60_sec=rt60_sec,
            pre_delay_ms=pre_delay_ms,
            hp_hz=hp_hz,
            lp_hz=lp_hz,
            ir_path=ir_path,
            ir_name=ir_name,
        )
        return self.add_stage(
            lambda b: convolve_reverb(
                b,
                preset=preset,
                wet=wet,
                dry=dry,
                mix=mix,
                rt60_sec=rt60_sec,
                pre_delay_ms=pre_delay_ms,
                true_stereo=true_stereo,
                hp_hz=hp_hz,
                lp_hz=lp_hz,
                ir_path=ir_path,
                ir_name=ir_name,
                preserve_tail=preserve_tail,
                tail_sec=tail_sec,
            )
        )

    def mono_below(
        self,
        cutoff_hz: Annotated[
            float, Param(min=30.0, max=500.0, unit="Hz", description="Frequency below which stereo is collapsed to mono")
        ] = 120.0,
    ) -> FXChain:
        """Collapse low frequencies below `cutoff_hz` to mono for tight sub phase coherence."""
        cutoff_hz = validate_hz("cutoff_hz", cutoff_hz)
        return self.add_stage(lambda b: mono_below_hz(b, cutoff_hz=cutoff_hz))

    def stereo_width(
        self,
        width: Annotated[
            float, Param(min=0.0, unit="ratio", description="Mid/Side stereo width (0.0=mono, 1.0=original)")
        ] = 1.2,
        *,
        mono_below_hz: float | None = None,
    ) -> FXChain:
        """Adjust Mid/Side stereo width (`0.0`=mono, `1.0`=original, `1.5`=wide)."""
        width = validate_non_negative("width", width)
        return self.add_stage(
            lambda b: b.apply_width(width, mono_below_hz=mono_below_hz)
        )

    def multiband_comp(
        self,
        *,
        ratio_lo: float = 2.0,
        ratio_mid: float = 2.2,
        ratio_hi: float = 2.5,
        thresh_lo: float = 0.22,
        thresh_mid: float = 0.18,
        thresh_hi: float = 0.12,
        low_hz: float = 200.0,
        high_hz: float = 4000.0,
    ) -> FXChain:
        """3-band LR4 mastering multiband compressor."""
        from vibewhl.fx.master import apply_3band_mbc

        return self.add_stage(
            lambda b: apply_3band_mbc(
                b,
                ratio_lo=ratio_lo,
                ratio_mid=ratio_mid,
                ratio_hi=ratio_hi,
                thresh_lo=thresh_lo,
                thresh_mid=thresh_mid,
                thresh_hi=thresh_hi,
                low_hz=low_hz,
                high_hz=high_hz,
            ),
            name="multiband_comp",
        )

    def tape_warmth(self, warmth: float = 0.0, *, oversample: int = 4) -> FXChain:
        """Gentle even-harmonic warm tape saturation with HF roll-off and DC blocker."""
        from vibewhl.fx.master import apply_tape_warmth

        return self.add_stage(
            lambda b: apply_tape_warmth(b, warmth=warmth, oversample=oversample),
            name="tape_warmth",
        )

    def ultrasonic_lowpass(self, cutoff_hz: float = 18500.0, order: int = 4) -> FXChain:
        """Butterworth ultrasonic lowpass filter to clean dense HF peaks before limiting."""
        from vibewhl.fx.master import apply_ultrasonic_lowpass

        return self.add_stage(
            lambda b: apply_ultrasonic_lowpass(b, cutoff_hz=cutoff_hz, order=order),
            name="ultrasonic_lowpass",
        )

    def soft_clipper(
        self,
        ceiling_db: float = -0.9,
        oversample: int = 4,
        drive_db: float = 0.0,
    ) -> FXChain:
        """Oversampled tanh soft-clipper to tame transients without aliasing."""
        from vibewhl.fx.master import apply_soft_clipper

        return self.add_stage(
            lambda b: apply_soft_clipper(
                b,
                ceiling_db=ceiling_db,
                oversample=oversample,
                drive_db=drive_db,
            ),
            name="soft_clipper",
        )

    def mid_side_eq(
        self,
        *,
        mid_hp_hz: float | None = None,
        mid_low_hz: float = 120.0,
        mid_low_db: float = 0.0,
        mid_peak_hz: float = 1000.0,
        mid_peak_db: float = 0.0,
        mid_peak_q: float = 1.0,
        mid_high_hz: float = 8000.0,
        mid_high_db: float = 0.0,
        side_hp_hz: float | None = None,
        side_low_hz: float = 120.0,
        side_low_db: float = 0.0,
        side_peak_hz: float = 2500.0,
        side_peak_db: float = 0.0,
        side_peak_q: float = 1.0,
        side_high_hz: float = 8000.0,
        side_high_db: float = 0.0,
    ) -> FXChain:
        """Independent Mid/Side EQ with high-pass, low-shelf, peak, and high-shelf filters."""
        return self.add_stage(
            lambda b: _racks.mid_side_eq(
                b,
                mid_hp_hz=mid_hp_hz,
                mid_low_hz=mid_low_hz,
                mid_low_db=mid_low_db,
                mid_peak_hz=mid_peak_hz,
                mid_peak_db=mid_peak_db,
                mid_peak_q=mid_peak_q,
                mid_high_hz=mid_high_hz,
                mid_high_db=mid_high_db,
                side_hp_hz=side_hp_hz,
                side_low_hz=side_low_hz,
                side_low_db=side_low_db,
                side_peak_hz=side_peak_hz,
                side_peak_db=side_peak_db,
                side_peak_q=side_peak_q,
                side_high_hz=side_high_hz,
                side_high_db=side_high_db,
            )
        )

    def multiband_imager(
        self,
        crossovers: Sequence[float] = (140.0, 3500.0),
        widths: Sequence[float] = (0.0, 1.0, 1.25),
        *,
        linear_phase: bool = False,
    ) -> FXChain:
        """Multiband stereo imager applying per-band width across configurable crossovers."""
        return self.add_stage(
            lambda b: _racks.multiband_imager(
                b, crossovers=crossovers, widths=widths, linear_phase=linear_phase
            )
        )

    def haas_delay(
        self,
        delay_ms: float = 12.0,
        *,
        channel: Literal["left", "right"] = "right",
        mix: float = 1.0,
    ) -> FXChain:
        """Haas stereo widening delay (0.1..40.0 ms) with fractional-sample interpolation."""
        return self.add_stage(
            lambda b: _racks.haas_delay(b, delay_ms=delay_ms, channel=channel, mix=mix)
        )

    def channel_utility(
        self,
        *,
        dc_block: bool = False,
        swap_lr: bool = False,
        mono: bool = False,
        invert_left: bool = False,
        invert_right: bool = False,
        gain_db: float = 0.0,
    ) -> FXChain:
        """Channel utility: 10 Hz DC blocker, L/R swap, phase invert, mono sum, and trim gain."""
        return self.add_stage(
            lambda b: _racks.channel_utility(
                b,
                dc_block=dc_block,
                swap_lr=swap_lr,
                mono=mono,
                invert_left=invert_left,
                invert_right=invert_right,
                gain_db=gain_db,
            )
        )

    def saturate(
        self,
        drive_db: Annotated[float, Param(unit="dB", description="Saturation drive gain")] = 6.0,
        mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet saturation mix")] = 0.35,
        oversample: Annotated[int, Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor")] = 4,
    ) -> FXChain:
        """Warm analog soft-clipping saturation with dry/wet blend."""
        drive_db = validate_drive_db("drive_db", drive_db)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: analog_saturate(b, drive_db=drive_db, mix=mix, oversample=oversample)
        )

    def ping_pong_delay(
        self,
        delay_seconds: Annotated[
            float, Param(min=0.0, unit="s", description="Delay time per tap")
        ] = 0.375,
        feedback: Annotated[
            float, Param(min=0.0, max=0.85, unit="ratio", description="Cross-channel feedback amount")
        ] = 0.32,
        mix: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet delay mix")
        ] = 0.22,
        hp_hz: Annotated[
            float, Param(min=20.0, max=21600.0, unit="Hz", description="Wet high-pass filter frequency")
        ] = 300.0,
        lp_hz: Annotated[
            float, Param(min=20.0, max=21600.0, unit="Hz", description="Wet low-pass filter frequency")
        ] = 5500.0,
    ) -> FXChain:
        """Filtered stereo ping-pong delay."""
        delay_seconds = validate_time("delay_seconds", delay_seconds, allow_zero=False, unit="s")
        feedback = validate_range("feedback", feedback, min_value=0.0, max_value=1.0)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        hp_hz = validate_hz("hp_hz", hp_hz, allow_zero=True)
        lp_hz = validate_hz("lp_hz", lp_hz, allow_zero=False)
        return self.add_stage(
            lambda b: ping_pong_delay(
                b,
                delay_seconds=delay_seconds,
                feedback=feedback,
                mix=mix,
                hp_hz=hp_hz,
                lp_hz=lp_hz,
            )
        )

    def tempo_delay(
        self,
        note: str = "8n.",
        bpm: Annotated[float, Param(min=1.0, unit="BPM", description="Tempo in beats per minute")] = 120.0,
        *,
        feedback: Annotated[
            float, Param(min=0.0, max=0.85, unit="ratio", description="Delay feedback amount")
        ] = 0.35,
        ping_pong: bool = True,
        mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet delay mix")] = 0.25,
    ) -> FXChain:
        """Tempo-synced delay using vibewhl note notation (`'8n.'`, `'16n'`, `'4n'`)."""
        sec = _ext_fx.note_value_to_seconds(note, bpm)
        if ping_pong:
            return self.add_stage(
                lambda b: ping_pong_delay(b, delay_seconds=sec, feedback=feedback, mix=mix),
                name="tempo_delay",
            )
        return self.add_plugin(
            Delay(delay_seconds=sec, feedback=feedback, mix=mix),
            name="tempo_delay",
        )

    def eq3(
        self,
        low_db: Annotated[float, Param(unit="dB", description="Low band shelf gain")] = 0.0,
        mid_db: Annotated[float, Param(unit="dB", description="Mid band peaking gain")] = 0.0,
        high_db: Annotated[float, Param(unit="dB", description="High band shelf gain")] = 0.0,
        *,
        low_hz: Annotated[float, Param(min=20.0, unit="Hz", description="Low-band crossover frequency")] = 250.0,
        high_hz: Annotated[float, Param(min=100.0, unit="Hz", description="High-band crossover frequency")] = 3500.0,
    ) -> FXChain:
        """3-band EQ with adjustable crossover points (vibewhl `eq` / crossover EQ)."""
        low_hz_f = float(low_hz)
        high_hz_f = float(high_hz)
        mid_hz = float(np.sqrt(max(20.0, low_hz_f) * max(100.0, high_hz_f)))
        board = [
            LowShelfFilter(cutoff_frequency_hz=low_hz_f, gain_db=float(low_db), q=0.707),
            PeakFilter(cutoff_frequency_hz=mid_hz, gain_db=float(mid_db), q=0.7),
            HighShelfFilter(cutoff_frequency_hz=high_hz_f, gain_db=float(high_db), q=0.707),
        ]

        def _run_eq3(buf: AudioBuffer) -> AudioBuffer:
            if buf.num_samples == 0:
                return AudioBuffer.silence(0)
            out = run_pedalboard(board, buf.data, SAMPLE_RATE)
            return AudioBuffer(out).pad_or_trim(buf.num_samples)

        return self.add_stage(_run_eq3, name="eq3")

    def phaser(
        self,
        rate_hz: Annotated[
            float, Param(min=0.0, unit="Hz", description="Phaser LFO modulation rate")
        ] = 0.5,
        depth: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Phaser modulation depth")
        ] = 0.6,
        feedback: Annotated[
            float, Param(min=-1.0, max=1.0, unit="ratio", description="Phaser feedback resonance")
        ] = 0.35,
        mix: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet phaser mix")
        ] = 0.5,
    ) -> FXChain:
        """Sweeping notch phaser (vibewhl `phaser`)."""
        rate_hz = validate_hz("rate_hz", rate_hz, allow_zero=True)
        depth = validate_range("depth", depth, min_value=0.0, max_value=1.0)
        feedback = validate_range("feedback", feedback, min_value=-1.0, max_value=1.0)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_plugin(Phaser(rate_hz=rate_hz, depth=depth, feedback=feedback, mix=mix))

    def bitcrusher(
        self,
        bits: Annotated[
            float, Param(min=1.0, max=16.0, unit="bits", description="Quantization bit depth")
        ] = 8.0,
        sample_rate_div: Annotated[
            int, Param(min=1, unit="x", description="Sample-and-hold decimation factor")
        ] = 1,
        mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix")] = 0.5,
    ) -> FXChain:
        """Bit-depth and sample-rate crusher (vibewhl `bitcrusher` / bitcrush)."""
        return self.add_stage(
            lambda b: _ext_fx.bitcrusher(b, bits=bits, sample_rate_div=sample_rate_div, mix=mix)
        )

    def tremolo(
        self,
        rate_hz: Annotated[float, Param(min=0.0, unit="Hz", description="Tremolo LFO rate")] = 4.0,
        depth: Annotated[
            float, Param(min=0.0, max=1.0, unit="ratio", description="Amplitude modulation depth")
        ] = 0.5,
        stereo_phase_deg: Annotated[
            float, Param(unit="deg", description="L/R LFO phase offset in degrees")
        ] = 0.0,
    ) -> FXChain:
        """Amplitude tremolo (vibewhl `tremolo`)."""
        return self.add_stage(
            lambda b: _ext_fx.tremolo(
                b, rate_hz=rate_hz, depth=depth, stereo_phase_deg=stereo_phase_deg
            )
        )

    def flanger(
        self,
        rate_hz: Annotated[float, Param(min=0.0, unit="Hz", description="Flanger LFO rate")] = 0.4,
        depth_ms: Annotated[float, Param(min=0.0, unit="ms", description="Delay sweep depth")] = 3.0,
        delay_ms: Annotated[float, Param(min=0.0, unit="ms", description="Base comb delay time")] = 2.0,
        feedback: Annotated[
            float, Param(min=-0.85, max=0.85, unit="ratio", description="Comb feedback amount")
        ] = 0.35,
        mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet flanger mix")] = 0.5,
    ) -> FXChain:
        """Stereo flanger (stereo flanger)."""
        return self.add_stage(
            lambda b: _ext_fx.flanger(
                b,
                rate_hz=rate_hz,
                depth_ms=depth_ms,
                delay_ms=delay_ms,
                feedback=feedback,
                mix=mix,
            )
        )

    def lofi(
        self,
        wow: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Tape pitch-wobble depth")] = 0.35,
        tone: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Low-pass brightness control")] = 0.45,
        noise: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Vinyl hiss/crackle amount")] = 0.15,
        mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet lofi mix")] = 1.0,
        seed: int = 1337,
    ) -> FXChain:
        """Vintage tape wobble + band-limiting + vinyl noise (vibewhl `lofi`)."""
        return self.add_stage(
            lambda b: _ext_fx.lofi(b, wow=wow, tone=tone, noise=noise, mix=mix, seed=seed)
        )

    def resonant_filter(
        self,
        mode: Literal["lowpass", "highpass", "bandpass"] = "lowpass",
        cutoff_hz: Annotated[
            float, Param(min=25.0, max=21600.0, unit="Hz", description="Filter cutoff frequency")
        ] = 1200.0,
        q: Annotated[float, Param(min=0.1, max=18.0, unit="Q", description="Filter resonance Q")] = 1.5,
    ) -> FXChain:
        """Resonant LP/HP/BP filter (vibewhl `filter` / dual filter)."""
        _ext_fx.validate_resonant_filter_params(mode=mode, cutoff_hz=cutoff_hz, q=q)
        return self.add_stage(
            lambda b: _ext_fx.resonant_filter(b, mode=mode, cutoff_hz=cutoff_hz, q=q)
        )

    def bass_booster(
        self,
        freq_hz: Annotated[
            float, Param(min=30.0, max=400.0, unit="Hz", description="Low-band cutoff frequency")
        ] = 100.0,
        gain_db: Annotated[float, Param(unit="dB", description="Low-band boost gain")] = 6.0,
        ratio: Annotated[float, Param(min=0.0, unit="ratio", description="Harmonic saturation ratio")] = 2.0,
    ) -> FXChain:
        """Low-band harmonic bass booster (bass booster)."""
        return self.add_stage(
            lambda b: _ext_fx.bass_booster(b, freq_hz=freq_hz, gain_db=gain_db, ratio=ratio)
        )

    def waveshaper(
        self,
        drive: Annotated[float, Param(min=0.0, max=2.0, unit="ratio", description="Waveshaper drive amount")] = 0.5,
        mode: Literal["tanh", "fold", "hard", "asym"] = "tanh",
        mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix")] = 1.0,
        oversample: Annotated[int, Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor")] = 4,
    ) -> FXChain:
        """Non-linear waveshaper distortion (waveshaper)."""
        _ext_fx.validate_waveshaper_params(mode=mode)
        return self.add_stage(
            lambda b: _ext_fx.waveshaper(
                b, drive=drive, mode=mode, mix=mix, oversample=oversample
            )
        )

    def slew_distortion(
        self,
        max_slew: Annotated[
            float, Param(min=0.002, max=2.0, unit="amplitude/sample", description="Maximum sample-to-sample delta")
        ] = 0.15,
        drive: Annotated[float, Param(min=0.0, unit="ratio", description="Input drive multiplier")] = 1.5,
        mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix")] = 1.0,
        oversample: Annotated[int, Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor")] = 4,
    ) -> FXChain:
        """Slew-rate limiter distortion (slew distortion)."""
        return self.add_stage(
            lambda b: _ext_fx.slew_distortion(
                b, max_slew=max_slew, drive=drive, mix=mix, oversample=oversample
            )
        )

    def lomm(
        self,
        depth: Annotated[float | None, Param(min=0.0, max=1.0, unit="ratio", description="Multiband OTT depth")] = None,
        low_hz: Annotated[float, Param(min=50.0, max=800.0, unit="Hz", description="Low-mid crossover frequency")] = 200.0,
        high_hz: Annotated[
            float, Param(min=100.0, max=12000.0, unit="Hz", description="Mid-high crossover frequency")
        ] = 2500.0,
        up_ratio: Annotated[float, Param(min=1.0, unit="ratio", description="Upward compression ratio")] = 4.0,
        down_ratio: Annotated[float, Param(min=1.0, unit="ratio", description="Downward compression ratio")] = 4.0,
        *,
        mix: Annotated[float | None, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet OTT mix")] = None,
    ) -> FXChain:
        """upward/downward 3-band upward/downward multiband dynamics (multiband dynamics)."""
        if mix is not None and depth is not None:
            raise ValueError("FXChain.lomm: cannot specify both 'mix' and legacy 'depth' parameters")
        return self.add_stage(
            lambda b: _ext_fx.lomm(
                b,
                depth=depth,
                mix=mix,
                low_hz=low_hz,
                high_hz=high_hz,
                up_ratio=up_ratio,
                down_ratio=down_ratio,
            )
        )

    def dispersion(
        self,
        freq_hz: Annotated[
            float, Param(min=40.0, max=21600.0, unit="Hz", description="Allpass center frequency")
        ] = 800.0,
        stages: Annotated[int, Param(min=1, unit="stages", description="Number of cascaded allpass stages")] = 8,
        amount: Annotated[
            float | None, Param(min=0.0, max=0.99, unit="ratio", description="Allpass feedback/dispersion amount")
        ] = None,
        *,
        mix: Annotated[float | None, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix")] = None,
    ) -> FXChain:
        """Cascaded allpass phase disperser (allpass dispersion)."""
        if mix is not None and amount is not None:
            raise ValueError(
                "FXChain.dispersion: cannot specify both 'mix' and legacy 'amount' parameters"
            )
        return self.add_stage(
            lambda b: _ext_fx.dispersion(b, freq_hz=freq_hz, stages=stages, amount=amount, mix=mix)
        )

    def frequency_shifter(
        self,
        shift_hz: Annotated[float, Param(unit="Hz", description="Linear frequency shift in Hz")] = 5.0,
        mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix")] = 0.5,
    ) -> FXChain:
        """Single-sideband Hilbert frequency shifter (SSB frequency shifter)."""
        return self.add_stage(
            lambda b: _ext_fx.frequency_shifter(b, shift_hz=shift_hz, mix=mix)
        )

    def stereo_matrix(
        self,
        ll: Annotated[float, Param(unit="gain", description="Left-to-left routing gain")] = 1.0,
        lr: Annotated[float, Param(unit="gain", description="Right-to-left routing gain")] = 0.0,
        rl: Annotated[float, Param(unit="gain", description="Left-to-right routing gain")] = 0.0,
        rr: Annotated[float, Param(unit="gain", description="Right-to-right routing gain")] = 1.0,
    ) -> FXChain:
        """2x2 stereo channel routing matrix (stereo matrix)."""
        return self.add_stage(
            lambda b: _ext_fx.stereo_matrix(b, ll=ll, lr=lr, rl=rl, rr=rr)
        )

    def multitap_echo(
        self,
        taps_ms: Sequence[float] = (120.0, 240.0, 360.0),
        gains: Sequence[float] = (0.5, 0.35, 0.2),
        mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet echo mix")] = 0.3,
    ) -> FXChain:
        """Multi-tap stereo delay (multitap echo)."""
        return self.add_stage(
            lambda b: _ext_fx.multitap_echo(b, taps_ms=taps_ms, gains=gains, mix=mix)
        )

    def auto_pan(
        self,
        *,
        bpm: Annotated[float | None, Param(min=1.0, unit="BPM", description="Optional tempo for note-synced pan")] = None,
        note: str = "2n",
        rate_hz: Annotated[float | None, Param(min=0.0, unit="Hz", description="Optional free-running LFO rate")] = None,
        depth: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Stereo panning depth")] = 0.85,
        phase_deg: Annotated[float, Param(unit="deg", description="Initial LFO phase in degrees")] = 0.0,
    ) -> FXChain:
        """Tempo-synced stereo pendulum auto-panner."""
        if rate_hz is None:
            _ext_fx.note_value_to_seconds(note, float(bpm or 120.0))
        elif not np.isfinite(float(rate_hz)) or float(rate_hz) <= 0.0:
            raise ValueError(f"auto_pan rate_hz must be > 0, got {rate_hz!r}")
        return self.add_stage(
            lambda b: _ext_fx.auto_pan(
                b, bpm=bpm, note=note, rate_hz=rate_hz, depth=depth, phase_deg=phase_deg
            )
        )

    def tape_stop(
        self,
        *,
        start_sec: Annotated[float | None, Param(min=0.0, unit="s", description="Brake start time in seconds")] = None,
        duration_sec: Annotated[float | None, Param(min=0.0, unit="s", description="Brake duration in seconds")] = None,
        start_beat: Annotated[float | None, Param(min=0.0, unit="beats", description="Brake start time in beats")] = None,
        duration_beats: Annotated[float | None, Param(min=0.0, unit="beats", description="Brake duration in beats")] = None,
        timeline: Timeline | None = None,
        curve: Annotated[float, Param(min=0.1, unit="exponent", description="Deceleration curve exponent")] = 2.0,
        mute_after: bool = False,
        silence_after_beats: Annotated[float, Param(min=0.0, unit="beats", description="Silence gap after brake in beats")] = 0.0,
        silence_after_sec: Annotated[float, Param(min=0.0, unit="s", description="Silence gap after brake in seconds")] = 0.0,
    ) -> FXChain:
        """Vinyl brake / tape power-off pitch-down halt."""
        _ext_fx.validate_tape_stop_params(
            start_sec=start_sec,
            duration_sec=duration_sec,
            start_beat=start_beat,
            duration_beats=duration_beats,
            timeline=timeline,
            curve=curve,
            silence_after_beats=silence_after_beats,
            silence_after_sec=silence_after_sec,
        )
        return self.add_stage(
            lambda b: _ext_fx.tape_stop(
                b,
                start_sec=start_sec,
                duration_sec=duration_sec,
                start_beat=start_beat,
                duration_beats=duration_beats,
                timeline=timeline,
                curve=curve,
                mute_after=mute_after,
                silence_after_beats=silence_after_beats,
                silence_after_sec=silence_after_sec,
            )
        )

    def stutter_glitch(
        self,
        *,
        start_beat: Annotated[float, Param(min=0.0, unit="beats", description="Stutter window start beat")],
        duration_beats: Annotated[float, Param(min=0.0, unit="beats", description="Stutter window duration in beats")],
        timeline: Timeline,
        slice_note: str = "16n",
        accelerate: bool = False,
        bits: Annotated[float, Param(min=1.0, max=16.0, unit="bits", description="Bitcrush quantization depth")] = 6.0,
        sample_rate_div: Annotated[int, Param(min=1, unit="x", description="Sample-rate decimation factor")] = 4,
        mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet stutter mix")] = 1.0,
    ) -> FXChain:
        """Glitch / bitcrush stutter fill within a beat window."""
        _ext_fx.note_value_to_seconds(slice_note, timeline.bpm)
        return self.add_stage(
            lambda b: _ext_fx.stutter_glitch(
                b,
                start_beat=start_beat,
                duration_beats=duration_beats,
                timeline=timeline,
                slice_note=slice_note,
                accelerate=accelerate,
                bits=bits,
                sample_rate_div=sample_rate_div,
                mix=mix,
            )
        )

    def trance_gate(
        self,
        *,
        bpm: Annotated[float, Param(min=1.0, unit="BPM", description="Tempo in beats per minute")],
        note: str = "16n",
        duty: Annotated[float, Param(min=0.05, max=0.98, unit="ratio", description="Gate open duty cycle")] = 0.55,
        depth: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Gate attenuation depth")] = 1.0,
        attack_ms: Annotated[float, Param(min=0.0, unit="ms", description="Gate attack ramp time")] = 1.5,
        release_ms: Annotated[float, Param(min=0.0, unit="ms", description="Gate release ramp time")] = 3.5,
        pattern: Sequence[float] | None = None,
    ) -> FXChain:
        """Tempo-synced rhythmic gate/chopper."""
        bpm = validate_bpm("bpm", bpm)
        duty = validate_range(
            "duty", duty, min_value=0.0, max_value=1.0, min_inclusive=False, max_inclusive=True
        )
        depth = validate_range("depth", depth, min_value=0.0, max_value=1.0)
        attack_ms = validate_time("attack_ms", attack_ms, allow_zero=True, unit="ms")
        release_ms = validate_time("release_ms", release_ms, allow_zero=True, unit="ms")
        _ext_fx.note_value_to_seconds(note, bpm)
        return self.add_stage(
            lambda b: _ext_fx.trance_gate(
                b,
                bpm=bpm,
                note=note,
                duty=duty,
                depth=depth,
                attack_ms=attack_ms,
                release_ms=release_ms,
                pattern=pattern,
            )
        )

    def automated_filter(
        self,
        *,
        mode: Literal["lowpass", "highpass", "bandpass"] = "highpass",
        cutoff_lane: AutomationLane,
        timeline: Timeline,
        high_cutoff_lane: AutomationLane | None = None,
        mix_lane: AutomationLane | None = None,
        q: Annotated[float, Param(min=0.1, unit="Q", description="Filter resonance Q")] = 1.6,
        order: Annotated[int, Param(min=1, unit="order", description="Filter cascade order")] = 2,
        hop: Annotated[int, Param(min=1, unit="samples", description="Coefficient update hop size")] = 512,
    ) -> FXChain:
        """Click-free time-varying LP/HP/BP filter sweep driven by AutomationLane(s)."""
        _ext_fx.validate_automated_filter_params(mode=mode)
        return self.add_stage(
            lambda b: _ext_fx.automated_filter(
                b,
                mode=mode,
                cutoff_lane=cutoff_lane,
                timeline=timeline,
                high_cutoff_lane=high_cutoff_lane,
                mix_lane=mix_lane,
                q=q,
                order=order,
                hop=hop,
            )
        )

    def hard_cut(
        self,
        *,
        cut_sec: Annotated[float | None, Param(min=0.0, unit="s", description="Mute cut point in seconds")] = None,
        cut_beat: Annotated[float | None, Param(min=0.0, unit="beats", description="Mute cut point in beats")] = None,
        timeline: Timeline | None = None,
        fade_ms: Annotated[float, Param(min=0.0, unit="ms", description="Fade-out ramp duration before digital silence")] = 15.0,
    ) -> FXChain:
        """Abruptly mute audio (including all reverb/delay tails) to exact digital silence (0.0)."""
        _ext_fx.validate_hard_cut_params(
            cut_sec=cut_sec,
            cut_beat=cut_beat,
            timeline=timeline,
            fade_ms=fade_ms,
        )
        return self.add_stage(
            lambda b: _ext_fx.hard_cut(
                b, cut_sec=cut_sec, cut_beat=cut_beat, timeline=timeline, fade_ms=fade_ms
            )
        )

    def windowed(
        self,
        *,
        start_beat: Annotated[float, Param(min=0.0, unit="beats", description="Window start beat")],
        end_beat: Annotated[float, Param(min=0.0, unit="beats", description="Window end beat")],
        timeline: Timeline,
        fn: Callable[[AudioBuffer], AudioBuffer],
        fade_ms: Annotated[float, Param(min=0.0, unit="ms", description="Crossfade duration at window edges")] = 10.0,
    ) -> FXChain:
        """Apply `fn` (an FXChain or callable) only within `[start_beat, end_beat)`."""
        if not callable(fn):
            raise TypeError(f"windowed() fn must be callable, got {type(fn).__name__}")
        return self.add_stage(
            lambda b: _ext_fx.windowed_fx(
                b,
                start_beat=start_beat,
                end_beat=end_beat,
                timeline=timeline,
                fn=fn,
                fade_ms=fade_ms,
            )
        )

    def dynamic_eq(
        self,
        freq_hz: Annotated[
            float, Param(min=30.0, max=21600.0, unit="Hz", description="Target band center frequency")
        ] = 3200.0,
        *,
        q: Annotated[float, Param(min=0.25, max=16.0, unit="Q", description="Band filter quality factor")] = 1.4,
        threshold_db: Annotated[float, Param(unit="dB", description="Band detection threshold")] = -24.0,
        max_cut_db: Annotated[float, Param(min=0.0, unit="dB", description="Maximum dynamic attenuation")] = 5.0,
        ratio: Annotated[float, Param(min=1.0, unit="ratio", description="Dynamic attenuation ratio")] = 3.0,
        attack_ms: Annotated[float, Param(min=0.0, unit="ms", description="Detector attack time")] = 8.0,
        release_ms: Annotated[float, Param(min=0.0, unit="ms", description="Detector release time")] = 90.0,
        trigger: AudioBuffer | None = None,
    ) -> FXChain:
        """Dynamic EQ: attenuates a target band only when `trigger`/input has band energy above `threshold_db`."""
        return self.add_stage(
            lambda b: _ext_fx.dynamic_eq(
                b,
                freq_hz=freq_hz,
                q=q,
                threshold_db=threshold_db,
                max_cut_db=max_cut_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
                trigger=trigger,
            ),
            name="dynamic_eq",
            params={
                "freq_hz": freq_hz,
                "q": q,
                "threshold_db": threshold_db,
                "max_cut_db": max_cut_db,
                "ratio": ratio,
                "attack_ms": attack_ms,
                "release_ms": release_ms,
                "trigger": trigger,
            },
        )

    def transient_shaper(
        self,
        attack: Annotated[
            float, Param(min=-1.0, max=1.0, unit="ratio", description="Attack transient boost (>0) or soften (<0)")
        ] = 0.35,
        sustain: Annotated[
            float, Param(min=-1.0, max=1.0, unit="ratio", description="Sustain tail boost (>0) or tighten (<0)")
        ] = 0.0,
        ceiling_db: Annotated[
            float | None, Param(unit="dBFS", description="Optional output peak guard ceiling")
        ] = None,
    ) -> FXChain:
        """Level-independent differential-envelope transient shaper."""
        from vibewhl.fx.studio_chains import transient_shaper

        return self.add_stage(
            lambda b: transient_shaper(b, attack=attack, sustain=sustain, ceiling_db=ceiling_db),
            name="transient_shaper",
        )

    def console_strip(
        self,
        *,
        hpf_hz: Annotated[float, Param(min=20.0, max=21600.0, unit="Hz", description="High-pass filter cutoff")] = 20.0,
        lpf_hz: Annotated[float, Param(min=20.0, max=21600.0, unit="Hz", description="Low-pass filter cutoff")] = 20000.0,
        low_db: Annotated[float, Param(unit="dB", description="Low shelf EQ gain")] = 0.0,
        low_mid_db: Annotated[float, Param(unit="dB", description="Low-mid peaking EQ gain")] = 0.0,
        high_mid_db: Annotated[float, Param(unit="dB", description="High-mid peaking EQ gain")] = 0.0,
        high_db: Annotated[float, Param(unit="dB", description="High shelf EQ gain")] = 0.0,
        low_hz: Annotated[float, Param(min=20.0, max=21600.0, unit="Hz", description="Low shelf frequency")] = 80.0,
        low_mid_hz: Annotated[float, Param(min=20.0, max=21600.0, unit="Hz", description="Low-mid band frequency")] = 250.0,
        high_mid_hz: Annotated[float, Param(min=20.0, max=21600.0, unit="Hz", description="High-mid band frequency")] = 2500.0,
        high_hz: Annotated[float, Param(min=20.0, max=21600.0, unit="Hz", description="High shelf frequency")] = 10000.0,
        low_mid_q: Annotated[float, Param(min=0.1, unit="Q", description="Low-mid peaking Q")] = 0.9,
        high_mid_q: Annotated[float, Param(min=0.1, unit="Q", description="High-mid peaking Q")] = 1.1,
        threshold_db: Annotated[float, Param(unit="dB", description="VCA compressor threshold")] = -18.0,
        ratio: Annotated[float, Param(min=1.0, unit="ratio", description="VCA compressor ratio")] = 2.0,
        attack_ms: Annotated[float, Param(min=0.0, unit="ms", description="VCA compressor attack time")] = 10.0,
        release_ms: Annotated[float, Param(min=0.0, unit="ms", description="VCA compressor release time")] = 100.0,
        knee_db: Annotated[float, Param(min=0.0, unit="dB", description="Soft-knee width")] = 6.0,
        makeup_db: Annotated[float, Param(unit="dB", description="Post-compressor makeup gain")] = 0.0,
        warmth: Annotated[float, Param(min=-1.0, max=1.0, unit="ratio", description="Console harmonic warmth/saturation")] = 0.0,
        mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet strip mix")] = 1.0,
        oversample: Annotated[int, Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor")] = 4,
    ) -> FXChain:
        """Clean-room SSL/Harrison-style channel/bus strip."""
        from vibewhl.fx.console import console_strip

        hpf_hz = validate_hz("hpf_hz", hpf_hz, allow_zero=True)
        lpf_hz = validate_hz("lpf_hz", lpf_hz, allow_zero=False)
        low_db = validate_db("low_db", low_db)
        low_mid_db = validate_db("low_mid_db", low_mid_db)
        high_mid_db = validate_db("high_mid_db", high_mid_db)
        high_db = validate_db("high_db", high_db)
        low_hz = validate_hz("low_hz", low_hz)
        low_mid_hz = validate_hz("low_mid_hz", low_mid_hz)
        high_mid_hz = validate_hz("high_mid_hz", high_mid_hz)
        high_hz = validate_hz("high_hz", high_hz)
        low_mid_q = validate_positive("low_mid_q", low_mid_q)
        high_mid_q = validate_positive("high_mid_q", high_mid_q)
        threshold_db = validate_db(
            "threshold_db", threshold_db, min_db=MIN_THRESHOLD_DB, max_db=MAX_THRESHOLD_DB
        )
        ratio = validate_ratio("ratio", ratio)
        attack_ms = validate_time("attack_ms", attack_ms, allow_zero=False, unit="ms")
        release_ms = validate_time("release_ms", release_ms, allow_zero=False, unit="ms")
        knee_db = validate_non_negative("knee_db", knee_db, unit="dB")
        makeup_db = validate_db("makeup_db", makeup_db)
        warmth = validate_finite("warmth", warmth)

        return self.add_stage(
            lambda b: console_strip(
                b,
                hpf_hz=hpf_hz,
                lpf_hz=lpf_hz,
                low_db=low_db,
                low_mid_db=low_mid_db,
                high_mid_db=high_mid_db,
                high_db=high_db,
                low_hz=low_hz,
                low_mid_hz=low_mid_hz,
                high_mid_hz=high_mid_hz,
                high_hz=high_hz,
                low_mid_q=low_mid_q,
                high_mid_q=high_mid_q,
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
                knee_db=knee_db,
                makeup_db=makeup_db,
                warmth=warmth,
                mix=mix,
                oversample=oversample,
            ),
            name="console_strip",
        )

    def optical_leveler(
        self,
        *,
        threshold_db: Annotated[float, Param(unit="dB", description="Optical leveler threshold")] = -18.0,
        ratio: Annotated[float, Param(min=1.0, unit="ratio", description="Compression ratio")] = 3.0,
        attack_ms: Annotated[float, Param(min=0.0, unit="ms", description="Opto cell attack time")] = 10.0,
        release_ms: Annotated[float, Param(min=0.0, unit="ms", description="Fast initial release time")] = 120.0,
        slow_release_ms: Annotated[float, Param(min=0.0, unit="ms", description="Program-dependent slow tail release")] = 1500.0,
        makeup_db: Annotated[float, Param(unit="dB", description="Output makeup gain")] = 0.0,
        mode: Literal["compress", "limit"] = "compress",
        mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet parallel mix")] = 1.0,
        harmonics: Annotated[float, Param(min=0.0, max=0.5, unit="ratio", description="Tube/transformer harmonic sheen")] = 0.15,
        oversample: Annotated[int, Param(min=1, max=8, unit="x", description="Nonlinear oversampling factor")] = 4,
    ) -> FXChain:
        """Program-dependent LA-2A-style optical leveler."""
        from vibewhl.fx.dynamics import optical_leveler, validate_optical_leveler_params

        validate_optical_leveler_params(mode=mode)
        return self.add_stage(
            lambda b: optical_leveler(
                b,
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=attack_ms,
                release_ms=release_ms,
                slow_release_ms=slow_release_ms,
                makeup_db=makeup_db,
                mode=mode,
                mix=mix,
                harmonics=harmonics,
                oversample=oversample,
            ),
            name="optical_leveler",
        )

    def multiband_saturator(
        self,
        *,
        crossover_hz: Sequence[float] = (120.0, 800.0, 4000.0),
        style: Literal["tube", "tape", "transistor", "fuzz"] = "tube",
        drive_db: Annotated[float, Param(unit="dB", description="Per-band saturation drive")] = 6.0,
        mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix")] = 1.0,
        oversample: Annotated[
            int,
            Param(
                min=1,
                max=8,
                choices=(1, 2, 4, 8),
                unit="x",
                description="Oversampling factor (1, 2, 4, or 8)",
            ),
        ] = 4,
        auto_gain: bool = True,
    ) -> FXChain:
        """4-band Linkwitz-Riley crossover saturator with soxr oversampling."""
        from vibewhl.fx.saturation import (
            multiband_saturator,
            validate_multiband_saturator_params,
        )

        drive_db = validate_drive_db("drive_db", drive_db)
        oversample = validate_oversample(oversample)
        mix = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        validate_multiband_saturator_params(
            crossover_hz=crossover_hz, style=style, oversample=oversample
        )
        return self.add_stage(
            lambda b: multiband_saturator(
                b,
                crossover_hz=crossover_hz,
                style=style,
                drive_db=drive_db,
                mix=mix,
                oversample=oversample,
                auto_gain=auto_gain,
            ),
            name="multiband_saturator",
        )

    def shimmer_reverb(
        self,
        *,
        preset: str = "shimmer",
        wet: Annotated[float | None, Param(min=0.0, unit="ratio", description="Wet shimmer reverb level")] = None,
        dry: Annotated[float | None, Param(min=0.0, unit="ratio", description="Dry pass-through level")] = None,
        mix: Annotated[float | None, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix blend")] = None,
        rt60_sec: Annotated[float, Param(min=0.5, max=30.0, unit="s", description="Reverb decay time (RT60)")] = 4.0,
        shift_semitones: Annotated[
            float, Param(min=-24.0, max=24.0, unit="semitones", description="Feedback pitch shift interval")
        ] = 12.0,
        feedback: Annotated[float, Param(min=0.0, max=0.78, unit="ratio", description="Shimmer feedback amount")] = 0.55,
        hp_hz: Annotated[float, Param(min=20.0, max=2000.0, unit="Hz", description="Wet high-pass filter cutoff")] = 180.0,
        lp_hz: Annotated[float, Param(min=500.0, max=20000.0, unit="Hz", description="Wet low-pass filter cutoff")] = 8500.0,
    ) -> FXChain:
        """Shimmer / supermassive lush pitch-shifted feedback reverb."""
        from vibewhl.fx.reverb import shimmer_reverb

        if mix is not None and (wet is not None or dry is not None):
            raise ValueError(
                "FXChain.shimmer_reverb: cannot specify both 'mix' and legacy 'wet'/'dry' parameters"
            )
        validate_shimmer_reverb_preset(preset)
        return self.add_stage(
            lambda b: shimmer_reverb(
                b,
                preset=preset,
                wet=wet,
                dry=dry,
                mix=mix,
                rt60_sec=rt60_sec,
                shift_semitones=shift_semitones,
                feedback=feedback,
                hp_hz=hp_hz,
                lp_hz=lp_hz,
            ),
            name="shimmer_reverb",
        )

    def supermassive_reverb(
        self,
        *,
        preset: str = "supermassive",
        wet: Annotated[float | None, Param(min=0.0, unit="ratio", description="Wet reverb level")] = None,
        dry: Annotated[float | None, Param(min=0.0, unit="ratio", description="Dry pass-through level")] = None,
        mix: Annotated[float | None, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix blend")] = None,
        rt60_sec: Annotated[float, Param(min=0.5, max=30.0, unit="s", description="Reverb decay time (RT60)")] = 8.0,
        shift_semitones: Annotated[
            float, Param(min=-24.0, max=24.0, unit="semitones", description="Feedback pitch shift interval")
        ] = 12.0,
        feedback: Annotated[float, Param(min=0.0, max=0.85, unit="ratio", description="Feedback density amount")] = 0.55,
        hp_hz: Annotated[float, Param(min=20.0, max=2000.0, unit="Hz", description="Wet high-pass filter cutoff")] = 180.0,
        lp_hz: Annotated[float, Param(min=500.0, max=20000.0, unit="Hz", description="Wet low-pass filter cutoff")] = 8500.0,
    ) -> FXChain:
        """Supermassive wall-of-sound shimmer reverb."""
        from vibewhl.fx.reverb import supermassive_reverb as _supermassive_reverb

        if mix is not None and (wet is not None or dry is not None):
            raise ValueError(
                "FXChain.supermassive_reverb: cannot specify both 'mix' and legacy 'wet'/'dry' parameters"
            )
        validate_shimmer_reverb_preset(preset)
        return self.add_stage(
            lambda b: _supermassive_reverb(
                b,
                preset=preset,
                wet=wet,
                dry=dry,
                mix=mix,
                rt60_sec=rt60_sec,
                shift_semitones=shift_semitones,
                feedback=feedback,
                hp_hz=hp_hz,
                lp_hz=lp_hz,
            ),
            name="supermassive_reverb",
        )

    def future_bass_wobble(
        self,
        *,
        segments: Sequence[tuple[float, float, float, str, float, float, float]],
        timeline: Timeline,
        q: float = 1.1,
        hop: int = 64,
    ) -> FXChain:
        """Tempo-synced future-bass LFO lowpass wobble filter."""
        segs = list(segments)
        return self.add_stage(
            lambda b: _ext_fx.future_bass_wobble(
                b, segments=segs, timeline=timeline, q=float(q), hop=int(hop)
            ),
            name="future_bass_wobble",
        )

    def sidechain_duck(
        self,
        trigger: AudioBuffer | None = None,
        *,
        threshold_db: float = -24.0,
        ratio: float = 6.0,
        attack_ms: float = 5.0,
        release_ms: float = 120.0,
    ) -> FXChain:
        """Duck audio using an explicit ``trigger`` or ``process(..., sidechain_trigger=...)`` key."""
        from vibewhl.fx.routing import sidechain_duck as _sidechain_duck

        def _run(buf: AudioBuffer) -> AudioBuffer:
            if trigger is None:
                return AudioBuffer(buf.data.copy())
            return _sidechain_duck(
                buf,
                trigger,
                threshold_db=float(threshold_db),
                ratio=float(ratio),
                attack_ms=float(attack_ms),
                release_ms=float(release_ms),
            )

        return self.add_stage(_run, name="sidechain_duck")

    def parallel_saturate(
        self,
        drive_db: float = 14.0,
        mix: float = 0.25,
    ) -> FXChain:
        """Blend unity-RMS soft-clipped parallel saturation back into the signal."""
        from vibewhl.fx.routing import parallel_saturate as _parallel_saturate

        return self.add_stage(
            lambda b: _parallel_saturate(b, drive_db=float(drive_db), mix=float(mix)),
            name="parallel_saturate",
        )

    def dynamic_vocal_pocket(
        self,
        vocal: AudioBuffer | None = None,
        *,
        threshold_db: float = -24.0,
        ratio: float = 3.0,
        attack_ms: float = 10.0,
        release_ms: float = 140.0,
    ) -> FXChain:
        """Gently duck an instrumental bus whenever a vocal key buffer is active."""
        from vibewhl.fx.routing import dynamic_vocal_pocket as _dynamic_vocal_pocket

        def _run(buf: AudioBuffer) -> AudioBuffer:
            if vocal is None:
                return AudioBuffer(buf.data.copy())
            return _dynamic_vocal_pocket(
                buf,
                vocal,
                threshold_db=float(threshold_db),
                ratio=float(ratio),
                attack_ms=float(attack_ms),
                release_ms=float(release_ms),
            )

        return self.add_stage(_run, name="dynamic_vocal_pocket")

    def multiband_sidechain_duck(
        self,
        trigger: AudioBuffer | None = None,
        *,
        threshold_db: float = -24.0,
        ratio: float = 4.0,
        max_depth_db: float = 9.0,
        attack_ms: float = 3.0,
        release_ms: float = 95.0,
        low_hz: float | None = None,
        high_hz: float | None = None,
        key_hp_hz: float | None = None,
        key_lp_hz: float | None = None,
    ) -> FXChain:
        """Full-band or multiband envelope-follower sidechain ducker with optional key filtering."""
        from vibewhl.fx.routing import (
            multiband_sidechain_duck as _multiband_sidechain_duck,
        )

        def _run(buf: AudioBuffer) -> AudioBuffer:
            if trigger is None:
                return AudioBuffer(buf.data.copy())
            return _multiband_sidechain_duck(
                buf,
                trigger,
                threshold_db=float(threshold_db),
                ratio=float(ratio),
                max_depth_db=float(max_depth_db),
                attack_ms=float(attack_ms),
                release_ms=float(release_ms),
                low_hz=low_hz,
                high_hz=high_hz,
                key_hp_hz=key_hp_hz,
                key_lp_hz=key_lp_hz,
            )

        return self.add_stage(_run, name="multiband_sidechain_duck")

    def master_bus(
        self,
        *,
        target_lufs: float = -10.5,
        ceiling_dbtp: float = -1.0,
        tolerance_lufs: float = 0.15,
        max_iters: int = 16,
        look: str | Any | None = None,
    ) -> FXChain:
        """Iterative LUFS + 4x oversampled true-peak mastering bus."""
        from vibewhl.fx.master import master_bus as _master_bus

        return self.add_stage(
            lambda b: _master_bus(
                b,
                target_lufs=float(target_lufs),
                ceiling_dbtp=float(ceiling_dbtp),
                tolerance_lufs=float(tolerance_lufs),
                max_iters=int(max_iters),
                look=look,
            ),
            name="master_bus",
        )

    def ducked_dark_echo(
        self,
        *,
        bpm: float = 120.0,
        note: str = "4n",
        feedback: float = 0.35,
        mix: float = 0.25,
        hp_hz: float = 280.0,
        lp_hz: float = 6000.0,
        duck_amount: float = 0.40,
        wet_only: bool = False,
    ) -> FXChain:
        """Tempo-synced dark filtered ping-pong echo that ducks cleanly under the dry signal."""
        from vibewhl.fx.studio_chains import ducked_dark_echo as _ducked_dark_echo

        return self.add_stage(
            lambda b: _ducked_dark_echo(
                b,
                bpm=float(bpm),
                note=str(note),
                feedback=float(feedback),
                mix=float(mix),
                hp_hz=float(hp_hz),
                lp_hz=float(lp_hz),
                duck_amount=float(duck_amount),
                wet_only=bool(wet_only),
            ),
            name="ducked_dark_echo",
        )

    def de_harsh_eq(
        self,
        *,
        harsh_cut_db: float = -3.0,
        mud_cut_db: float = -1.8,
        cymbal_tame_db: float = -2.0,
    ) -> FXChain:
        """Studio anti-harshness EQ carving 300 Hz mud, 2.8 kHz fatigue, and 9.5 kHz fizz."""
        from vibewhl.fx.studio_chains import de_harsh_eq as _de_harsh_eq

        return self.add_stage(
            lambda b: _de_harsh_eq(
                b,
                harsh_cut_db=float(harsh_cut_db),
                mud_cut_db=float(mud_cut_db),
                cymbal_tame_db=float(cymbal_tame_db),
            ),
            name="de_harsh_eq",
        )

    def guitar_amp(
        self,
        model: Literal["clean_twin", "british_crunch", "modern_high_gain", "bass_tube"] = "british_crunch",
        *,
        gain: float = 0.5,
        bass: float = 0.5,
        mid: float = 0.5,
        treble: float = 0.5,
        presence: float = 0.5,
        sag: float = 0.25,
        output_db: float = 0.0,
        mix: float = 1.0,
        oversample: int = 4,
    ) -> FXChain:
        """Standalone guitar/bass tube amp with 4x oversampled waveshaping and 3-band tone stack."""
        from vibewhl.fx.amp_cab import guitar_amp as _guitar_amp

        return self.add_stage(
            lambda b: _guitar_amp(
                b,
                model=model,
                gain=gain,
                bass=bass,
                mid=mid,
                treble=treble,
                presence=presence,
                sag=sag,
                output_db=output_db,
                mix=mix,
                oversample=oversample,
            ),
            name="guitar_amp",
        )

    def cabinet_ir(
        self,
        preset: Annotated[
            str,
            Param(
                choices=("1x12_open", "2x12_combo", "4x12_vintage", "8x10_bass"),
                description="Built-in speaker cabinet IR preset",
            ),
        ] = "4x12_vintage",
        *,
        ir_path: str | Path | None = None,
        mix: float = 1.0,
        output_db: float = 0.0,
    ) -> FXChain:
        """Minimum-phase speaker cabinet IR convolution with built-in presets or custom WAV IR."""
        from vibewhl.fx.amp_cab import cabinet_ir as _cabinet_ir

        return self.add_stage(
            lambda b: _cabinet_ir(
                b,
                preset=preset,
                ir_path=ir_path,
                mix=mix,
                output_db=output_db,
            ),
            name="cabinet_ir",
        )

    def vocoder(
        self,
        *,
        carrier: AudioBuffer | Literal["saw", "noise", "saw_noise"] = "saw",
        bands: int = 24,
        low_hz: float = 80.0,
        high_hz: float = 8000.0,
        attack_ms: float = 5.0,
        release_ms: float = 30.0,
        formant_shift_bands: float = 0.0,
        carrier_freq_hz: float = 110.0,
        mix: float = 1.0,
    ) -> FXChain:
        """16-to-32-band Linkwitz-Riley (LR4) channel vocoder with external or internal carrier."""
        from vibewhl.fx.vocal_dsp import vocoder as _vocoder

        return self.add_stage(
            lambda b: _vocoder(
                b,
                carrier=carrier,
                bands=bands,
                low_hz=low_hz,
                high_hz=high_hz,
                attack_ms=attack_ms,
                release_ms=release_ms,
                formant_shift_bands=formant_shift_bands,
                carrier_freq_hz=carrier_freq_hz,
                mix=mix,
            ),
            name="vocoder",
        )

    def pitch_correct(
        self,
        *,
        key: str = "C",
        scale: str = "major",
        retune_speed: float = 0.8,
        humanize: float = 0.0,
        fmin: float = 65.0,
        fmax: float = 1000.0,
        mix: float = 1.0,
    ) -> FXChain:
        """Scale-quantized vocal pitch correction using `librosa.pyin` F0 tracking."""
        from vibewhl.fx.vocal_dsp import pitch_correct as _pitch_correct

        return self.add_stage(
            lambda b: _pitch_correct(
                b,
                key=key,
                scale=scale,
                retune_speed=retune_speed,
                humanize=humanize,
                fmin=fmin,
                fmax=fmax,
                mix=mix,
            ),
            name="pitch_correct",
        )

    def formant_shift(
        self,
        semitones: float = 0.0,
        *,
        n_fft: int = 2048,
        hop_length: int = 512,
        cepstral_order: int = max(32, round(SAMPLE_RATE / 480.0)),
        mix: float = 1.0,
    ) -> FXChain:
        """Cepstral spectral-envelope formant shifter preserving fundamental pitch."""
        from vibewhl.fx.vocal_dsp import formant_shift as _formant_shift

        return self.add_stage(
            lambda b: _formant_shift(
                b,
                semitones=semitones,
                n_fft=n_fft,
                hop_length=hop_length,
                cepstral_order=cepstral_order,
                mix=mix,
            ),
            name="formant_shift",
        )

    def spectral_denoise(
        self,
        *,
        noise_profile: AudioBuffer | None = None,
        reduction_db: float = 12.0,
        floor_db: float = -24.0,
        smoothing: float = 0.6,
        n_fft: int = 2048,
        hop_length: int = 512,
        mix: float = 1.0,
    ) -> FXChain:
        """STFT Wiener-style broadband spectral denoiser with explicit or automatic noise-floor estimation."""
        from vibewhl.fx.restoration import spectral_denoise as _spectral_denoise

        red_db = validate_range("reduction_db", reduction_db, min_value=0.0, max_value=48.0, unit="dB")
        fl_db = validate_range("floor_db", floor_db, min_value=-60.0, max_value=0.0, unit="dB")
        smooth = validate_range("smoothing", smoothing, min_value=0.0, max_value=0.98)
        fft_size = validate_int_range("n_fft", n_fft, min_value=256, max_value=16384)
        hop = validate_int_range("hop_length", hop_length, min_value=32, max_value=fft_size // 2)
        m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: _spectral_denoise(
                b,
                noise_profile=noise_profile,
                reduction_db=red_db,
                floor_db=fl_db,
                smoothing=smooth,
                n_fft=fft_size,
                hop_length=hop,
                mix=m,
            ),
            name="spectral_denoise",
        )

    def de_hum(
        self,
        *,
        base_hz: float = 60.0,
        harmonics: int = 5,
        q: float = 35.0,
        depth_db: float = 24.0,
        mix: float = 1.0,
    ) -> FXChain:
        """Cascaded narrow-Q IIR notch filter bank removing 50/60 Hz mains hum and harmonics."""
        from vibewhl.fx.restoration import de_hum as _de_hum

        f0 = validate_hz("base_hz", base_hz, min_hz=20.0, max_hz=500.0)
        n_harm = validate_int_range("harmonics", harmonics, min_value=1, max_value=16)
        q_val = validate_range("q", q, min_value=2.0, max_value=120.0)
        depth = validate_range("depth_db", depth_db, min_value=0.0, max_value=60.0, unit="dB")
        m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: _de_hum(
                b,
                base_hz=f0,
                harmonics=n_harm,
                q=q_val,
                depth_db=depth,
                mix=m,
            ),
            name="de_hum",
        )

    def de_click(
        self,
        *,
        sensitivity: float = 0.5,
        max_click_ms: float = 2.0,
        mix: float = 1.0,
    ) -> FXChain:
        """Impulse click/pop detector and smooth interpolator preserving musical transients."""
        from vibewhl.fx.restoration import de_click as _de_click

        sens = validate_range("sensitivity", sensitivity, min_value=0.0, max_value=1.0)
        max_ms = validate_range("max_click_ms", max_click_ms, min_value=0.1, max_value=20.0, unit="ms")
        m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: _de_click(
                b,
                sensitivity=sens,
                max_click_ms=max_ms,
                mix=m,
            ),
            name="de_click",
        )

    def de_reverb(
        self,
        *,
        amount: float = 0.5,
        decay_ms: float = 250.0,
        floor_db: float = -18.0,
        n_fft: int = 2048,
        hop_length: int = 512,
        mix: float = 1.0,
    ) -> FXChain:
        """STFT late-reverberation suppressor attenuating room decay tails while preserving direct onsets."""
        from vibewhl.fx.restoration import de_reverb as _de_reverb

        amt = validate_range("amount", amount, min_value=0.0, max_value=1.0)
        decay = validate_range("decay_ms", decay_ms, min_value=20.0, max_value=2000.0, unit="ms")
        fl_db = validate_range("floor_db", floor_db, min_value=-48.0, max_value=0.0, unit="dB")
        fft_size = validate_int_range("n_fft", n_fft, min_value=256, max_value=16384)
        hop = validate_int_range("hop_length", hop_length, min_value=32, max_value=fft_size // 2)
        m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: _de_reverb(
                b,
                amount=amt,
                decay_ms=decay,
                floor_db=fl_db,
                n_fft=fft_size,
                hop_length=hop,
                mix=m,
            ),
            name="de_reverb",
        )

    def de_plosive(
        self,
        *,
        cutoff_hz: float = 120.0,
        threshold_db: float = -18.0,
        max_cut_db: float = 12.0,
        attack_ms: float = 2.0,
        release_ms: float = 60.0,
        mix: float = 1.0,
    ) -> FXChain:
        """Dynamic low-band plosive tamer attenuating P/B vocal pops while preserving vocal body."""
        from vibewhl.fx.restoration import de_plosive as _de_plosive

        fc = validate_hz("cutoff_hz", cutoff_hz, min_hz=40.0, max_hz=400.0)
        thresh = validate_range("threshold_db", threshold_db, min_value=-60.0, max_value=0.0, unit="dB")
        max_cut = validate_range("max_cut_db", max_cut_db, min_value=0.0, max_value=30.0, unit="dB")
        att = validate_range("attack_ms", attack_ms, min_value=0.2, max_value=50.0, unit="ms")
        rel = validate_range("release_ms", release_ms, min_value=5.0, max_value=500.0, unit="ms")
        m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
        return self.add_stage(
            lambda b: _de_plosive(
                b,
                cutoff_hz=fc,
                threshold_db=thresh,
                max_cut_db=max_cut,
                attack_ms=att,
                release_ms=rel,
                mix=m,
            ),
            name="de_plosive",
        )

    def tape_delay(
        self,
        delay_seconds: float = 0.35,
        feedback: float = 0.45,
        *,
        wow: float = 0.25,
        flutter: float = 0.15,
        saturation: float = 0.35,
        lp_hz: float = 4800.0,
        hp_hz: float = 160.0,
        mix: float = 0.35,
    ) -> FXChain:
        """Analog tape delay with wow/flutter LFOs, feedback saturation, and LP/HP damping."""
        return self.add_stage(
            lambda b: _ext_fx.tape_delay(
                b,
                delay_seconds=delay_seconds,
                feedback=feedback,
                wow=wow,
                flutter=flutter,
                saturation=saturation,
                lp_hz=lp_hz,
                hp_hz=hp_hz,
                mix=mix,
            ),
            name="tape_delay",
        )

    def rotary_speaker(
        self,
        speed: Literal["slow", "fast"] | float = "fast",
        *,
        horn_rate_hz: float | None = None,
        drum_rate_hz: float | None = None,
        crossover_hz: float = 800.0,
        doppler_depth: float = 0.5,
        am_depth: float = 0.45,
        stereo_width: float = 0.85,
        mix: float = 1.0,
    ) -> FXChain:
        """Split-band Leslie-style rotary speaker with horn/drum Doppler and AM stereo panning."""
        return self.add_stage(
            lambda b: _ext_fx.rotary_speaker(
                b,
                speed=speed,
                horn_rate_hz=horn_rate_hz,
                drum_rate_hz=drum_rate_hz,
                crossover_hz=crossover_hz,
                doppler_depth=doppler_depth,
                am_depth=am_depth,
                stereo_width=stereo_width,
                mix=mix,
            ),
            name="rotary_speaker",
        )

    def vibrato(
        self,
        rate_hz: float = 5.5,
        depth_cents: float = 25.0,
        *,
        stereo_phase_deg: float = 0.0,
        mix: float = 1.0,
    ) -> FXChain:
        """LFO fractional-delay pitch vibrato."""
        return self.add_stage(
            lambda b: _ext_fx.vibrato(
                b,
                rate_hz=rate_hz,
                depth_cents=depth_cents,
                stereo_phase_deg=stereo_phase_deg,
                mix=mix,
            ),
            name="vibrato",
        )

    @staticmethod
    def _apply_stage_mix(stage: FXStage, dry: AudioBuffer, wet: AudioBuffer) -> AudioBuffer:
        if stage.mix >= 1.0:
            return wet
        m = float(np.clip(stage.mix, 0.0, 1.0))
        length = max(dry.num_samples, wet.num_samples)
        dry_aligned = dry.pad_or_trim(length)
        wet_aligned = wet.pad_or_trim(length)
        out = dry_aligned.data.astype(np.float32) * (1.0 - m) + wet_aligned.data.astype(np.float32) * m
        return AudioBuffer(out.astype(np.float32))

    def _process_stage(
        self,
        stage: FXStage,
        current: AudioBuffer,
        *,
        sidechain_trigger: AudioBuffer | None = None,
        reset: bool = True,
    ) -> AudioBuffer:
        if not stage.enabled or stage.mix <= 0.0 or current.num_samples == 0:
            return current
        desc = FX_STAGE_REGISTRY.get(stage.method_name or stage.name)
        if (
            sidechain_trigger is not None
            and desc is not None
            and desc.supports_sidechain_context
            and desc.sidechain_param is not None
            and stage.params.get(desc.sidechain_param) is None
        ):
            bound_params = dict(stage.params)
            bound_params[desc.sidechain_param] = sidechain_trigger
            processor, is_plugin = desc.build_processor(bound_params)
            temp = FXStage(
                processor=processor,
                is_plugin=is_plugin,
                name=stage.name,
                enabled=True,
                mix=1.0,
                method_name=stage.method_name,
                params=bound_params,
            )
            wet = temp.process_wet(current, reset=reset)
            return self._apply_stage_mix(stage, current, wet)
        return stage.process(current, reset=reset)

    @staticmethod
    def _smooth_enabled_mask(on_mask: np.ndarray, ramp_samples: int = 32) -> np.ndarray:
        """Convert a boolean enable curve into a click-free [0, 1] float32 blend mask."""
        mask = on_mask.astype(np.float32)
        n = mask.size
        r = min(max(0, int(ramp_samples)), n // 2)
        if r <= 1 or n < 4 or bool(np.all(on_mask)) or not bool(np.any(on_mask)):
            return mask
        transitions = np.flatnonzero(on_mask[1:] != on_mask[:-1]) + 1
        out = mask.copy()
        for t in transitions:
            start = max(0, int(t) - r // 2)
            end = min(n, start + r)
            span = end - start
            if span <= 1:
                continue
            if on_mask[t]:
                out[start:end] = np.linspace(0.0, 1.0, span, dtype=np.float32)
            else:
                out[start:end] = np.linspace(1.0, 0.0, span, dtype=np.float32)
        return out

    @staticmethod
    def _apply_stage_mix_curve(
        dry: AudioBuffer, wet: AudioBuffer, mix_curve: np.ndarray
    ) -> AudioBuffer:
        length = max(dry.num_samples, wet.num_samples)
        dry_aligned = dry.pad_or_trim(length)
        wet_aligned = wet.pad_or_trim(length)
        m = np.asarray(mix_curve, dtype=np.float32).reshape(-1)
        if m.size < length:
            m = np.pad(m, (0, length - m.size), mode="edge")
        else:
            m = m[:length]
        m = np.clip(m, 0.0, 1.0)[np.newaxis, :]
        out = dry_aligned.data.astype(np.float32) * (1.0 - m) + wet_aligned.data.astype(np.float32) * m
        return AudioBuffer(out.astype(np.float32))

    def _process_stage_wet(
        self,
        stage: FXStage,
        current: AudioBuffer,
        *,
        sidechain_trigger: AudioBuffer | None = None,
        reset: bool = True,
    ) -> AudioBuffer:
        if current.num_samples == 0:
            return current
        desc = FX_STAGE_REGISTRY.get(stage.method_name or stage.name)
        if (
            sidechain_trigger is not None
            and desc is not None
            and desc.sidechain_param is not None
            and stage.params.get(desc.sidechain_param) is None
        ):
            bound_params = dict(stage.params)
            bound_params[desc.sidechain_param] = sidechain_trigger
            processor, is_plugin = desc.build_processor(bound_params)
            temp = FXStage(
                processor=processor,
                is_plugin=is_plugin,
                name=stage.name,
                enabled=True,
                mix=1.0,
                method_name=stage.method_name,
                params=bound_params,
            )
            return temp.process_wet(current, reset=reset)
        return stage.process_wet(current, reset=reset)

    def _process_stage_modulated(
        self,
        stage: FXStage,
        current: AudioBuffer,
        curves: dict[str, np.ndarray],
        *,
        sidechain_trigger: AudioBuffer | None = None,
    ) -> AudioBuffer:
        n = current.num_samples
        if n == 0:
            return current

        stage_mix_curve: np.ndarray | None = None
        enabled_curve: np.ndarray | None = None
        parallel_weight_curves: dict[int, np.ndarray] = {}
        const_overrides: dict[str, float] = {}
        varying: dict[str, np.ndarray] = {}

        for raw_param, raw_curve in curves.items():
            param = stage.param_name(raw_param)
            arr = np.asarray(raw_curve, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                continue
            if arr.size < n:
                arr = np.pad(arr, (0, n - arr.size), mode="edge")
            else:
                arr = arr[:n]
            if param == "enabled":
                enabled_curve = arr
                continue
            if stage._is_stage_mix_param(param):
                stage_mix_curve = arr
                continue
            w_idx = stage._parse_parallel_weight_index(param)
            if w_idx is not None:
                parallel_weight_curves[w_idx] = arr
                continue
            if float(np.ptp(arr)) < 1e-9:
                const_overrides[param] = float(arr[0])
            else:
                varying[param] = arr

        has_meta_mod = stage_mix_curve is not None or enabled_curve is not None
        if not stage.enabled and enabled_curve is None:
            return AudioBuffer(current.data.copy())
        if stage.mix <= 0.0 and stage_mix_curve is None:
            return AudioBuffer(current.data.copy())

        eff_mix: np.ndarray | None = None
        if has_meta_mod:
            mix_arr = (
                np.clip(stage_mix_curve, 0.0, 1.0).astype(np.float32)
                if stage_mix_curve is not None
                else np.full(n, float(np.clip(stage.mix, 0.0, 1.0)), dtype=np.float32)
            )
            if enabled_curve is not None:
                en_mask = self._smooth_enabled_mask(enabled_curve >= 0.5)
                eff_mix = mix_arr * en_mask
            else:
                eff_mix = mix_arr
            if float(np.max(eff_mix)) <= 0.0:
                return AudioBuffer(current.data.copy())

        def _finalize(wet_buf: AudioBuffer) -> AudioBuffer:
            if eff_mix is not None:
                return self._apply_stage_mix_curve(current, wet_buf, eff_mix)
            return self._apply_stage_mix(stage, current, wet_buf)

        if parallel_weight_curves and isinstance(stage.processor, ParallelFX):
            wet = stage.processor.process(current, weight_curves=parallel_weight_curves)
            return _finalize(wet)

        if const_overrides and stage.params:
            # If all modulation is constant, render exactly like a static stage.
            if all(abs(const_overrides[p] - stage.get_param(p)) < 1e-7 for p in const_overrides):
                const_overrides = {}
            elif not varying:
                try:
                    temp = stage.fresh_stage(const_overrides)
                    temp.enabled = True
                    temp.mix = 1.0
                    wet = self._process_stage_wet(temp, current, sidechain_trigger=sidechain_trigger)
                    return _finalize(wet)
                except (KeyError, ValueError, TypeError, RuntimeError):
                    pass
        if not varying:
            if eff_mix is not None:
                wet = self._process_stage_wet(stage, current, sidechain_trigger=sidechain_trigger)
                return _finalize(wet)
            return self._process_stage(stage, current, sidechain_trigger=sidechain_trigger)

        # Pedalboard Delay is stateful. Rebuilding a processor for overlapping
        # modulation blocks resets its delay line and drops all feedback repeats.
        # Evaluate the delay recurrence continuously across the full buffer for
        # varying delay_seconds, feedback, mix, simultaneous curves, and constant overrides.
        if stage.name == "delay" and set(varying) <= {"delay_seconds", "feedback", "mix"}:
            if "feedback" in varying:
                feedback = np.clip(varying["feedback"], 0.0, 0.999).astype(np.float32, copy=False)
            else:
                fb_val = float(
                    np.clip(
                        const_overrides.get("feedback", stage.get_param("feedback")),
                        0.0,
                        0.999,
                    )
                )
                feedback = np.full(n, fb_val, dtype=np.float32)
            if "mix" in varying:
                internal_mix = np.clip(varying["mix"], 0.0, 1.0)[np.newaxis, :]
            else:
                internal_mix = float(
                    np.clip(const_overrides.get("mix", stage.get_param("mix")), 0.0, 1.0)
                )

            if "delay_seconds" not in varying:
                eff_delay_sec = float(
                    const_overrides.get("delay_seconds", stage.get_param("delay_seconds"))
                )
                delay_samples = round(eff_delay_sec * SAMPLE_RATE)
                if delay_samples <= 0:
                    return AudioBuffer(current.data.copy())
                delayed = np.zeros_like(current.data, dtype=np.float32)
                for start in range(delay_samples, n, delay_samples):
                    indices = np.arange(start, min(start + delay_samples, n))
                    previous = indices - delay_samples
                    delayed[:, indices] = (
                        current.data[:, previous]
                        + delayed[:, previous] * feedback[previous][np.newaxis, :]
                    )
            else:
                # Continuous time-varying delay line with linear interpolation so
                # delay history persists across arbitrary delay lengths and curves.
                # Adaptive block stepping processes floor(min_delay) - 1 samples at a
                # time with vectorized NumPy indexing, falling back to single-sample
                # evaluation whenever delay drops below 2 samples.
                in_data = current.data.astype(np.float32, copy=False)
                delayed = np.zeros((2, n), dtype=np.float32)
                delay_samps = np.maximum(0.0, varying["delay_seconds"].astype(np.float64)) * float(
                    SAMPLE_RATE
                )
                pos = 0
                max_block = 8192
                while pos < n:
                    d0 = float(delay_samps[pos])
                    if d0 < 2.0:
                        if d0 <= 0.0:
                            delayed[0, pos] = in_data[0, pos]
                            delayed[1, pos] = in_data[1, pos]
                            pos += 1
                            continue
                        src = pos - d0
                        if src < 0.0:
                            pos += 1
                            continue
                        k0 = int(src)
                        frac = src - k0
                        if k0 >= pos:
                            delayed[0, pos] = in_data[0, pos]
                            delayed[1, pos] = in_data[1, pos]
                            pos += 1
                            continue
                        fb0 = float(feedback[k0])
                        v0_l = float(in_data[0, k0]) + float(delayed[0, k0]) * fb0
                        v0_r = float(in_data[1, k0]) + float(delayed[1, k0]) * fb0
                        if frac <= 0.0 or k0 + 1 >= pos:
                            delayed[0, pos] = v0_l
                            delayed[1, pos] = v0_r
                        else:
                            k1 = k0 + 1
                            fb1 = float(feedback[k1])
                            v1_l = float(in_data[0, k1]) + float(delayed[0, k1]) * fb1
                            v1_r = float(in_data[1, k1]) + float(delayed[1, k1]) * fb1
                            w0 = 1.0 - frac
                            delayed[0, pos] = w0 * v0_l + frac * v1_l
                            delayed[1, pos] = w0 * v0_r + frac * v1_r
                        pos += 1
                        continue

                    cand_step = min(n - pos, max_block, int(np.floor(d0)) - 1)
                    sub_d = delay_samps[pos : pos + cand_step]
                    min_d = float(np.min(sub_d))
                    if min_d < 2.0:
                        cand_step = int(np.argmax(sub_d < 2.0))
                        sub_d = delay_samps[pos : pos + cand_step]
                        min_d = float(np.min(sub_d))
                    step = min(cand_step, int(np.floor(min_d)) - 1)

                    idx = np.arange(pos, pos + step, dtype=np.int64)
                    src_arr = idx.astype(np.float64) - delay_samps[pos : pos + step]
                    valid = src_arr >= 0.0
                    if np.any(valid):
                        v_idx = idx[valid]
                        v_src = src_arr[valid]
                        k0_arr = np.floor(v_src).astype(np.int64)
                        frac_arr = v_src - k0_arr
                        k1_arr = k0_arr + 1
                        fb0_arr = feedback[k0_arr].astype(np.float64)[np.newaxis, :]
                        fb1_arr = feedback[k1_arr].astype(np.float64)[np.newaxis, :]
                        v0_arr = in_data[:, k0_arr].astype(np.float64) + delayed[:, k0_arr].astype(
                            np.float64
                        ) * fb0_arr
                        v1_arr = in_data[:, k1_arr].astype(np.float64) + delayed[:, k1_arr].astype(
                            np.float64
                        ) * fb1_arr
                        w1_arr = frac_arr[np.newaxis, :]
                        delayed[:, v_idx] = ((1.0 - w1_arr) * v0_arr + w1_arr * v1_arr).astype(
                            np.float32
                        )
                    pos += step
            plugin_out = (
                current.data.astype(np.float32) * (1.0 - internal_mix)
                + delayed.astype(np.float32) * internal_mix
            )
            return _finalize(AudioBuffer(plugin_out))

        hop = min(1024, max(64, n // 4 if n >= 256 else 64))
        if n <= 64:
            overrides = {p: float(v[0]) for p, v in varying.items()}
            overrides = {**const_overrides, **overrides}
            try:
                temp = stage.fresh_stage(overrides)
                temp.enabled = True
                temp.mix = 1.0  # original stage mix is applied once by _finalize
                wet = self._process_stage(temp, current, sidechain_trigger=sidechain_trigger)
                return _finalize(wet)
            except (KeyError, ValueError, TypeError, RuntimeError):
                return self._process_stage(stage, current, sidechain_trigger=sidechain_trigger)

        if stage.is_plugin:
            # Contiguous chunked streaming preserves Pedalboard internal DSP state
            # (reverb tails, chorus LFOs, filter histories) via reset=False.
            out = np.empty((2, n), dtype=np.float32)
            temp_stage: FXStage | None = None
            board: Pedalboard | None = None
            try:
                for start in range(0, n, hop):
                    end = min(n, start + hop)
                    mid = min(n - 1, start + (end - start) // 2)
                    overrides = {p: float(v[mid]) for p, v in varying.items()}
                    block_overrides = {**const_overrides, **overrides}
                    if temp_stage is None:
                        temp_stage = stage.fresh_stage(block_overrides)
                        temp_stage.enabled = True
                        temp_stage.mix = 1.0  # original stage mix applied once, below
                        board = Pedalboard([temp_stage.processor])
                        board.reset()
                    else:
                        assert board is not None
                        for _rk, _val in block_overrides.items():
                            _key = temp_stage.param_name(str(_rk))
                            _resolved = temp_stage._resolve_value(str(_rk), _key, float(_val))
                            _attr = _key
                            if not hasattr(temp_stage.processor, _attr):
                                mapped = _PLUGIN_ATTR_MAP.get(_key)
                                if mapped is not None and hasattr(temp_stage.processor, mapped):
                                    _attr = mapped
                            try:
                                setattr(temp_stage.processor, _attr, _resolved)
                                temp_stage.params[_key] = _resolved
                                temp_stage.plugin_config[_attr] = _resolved
                            except (AttributeError, RuntimeError, TypeError, ValueError):
                                temp_stage.set_param(str(_rk), float(_val))
                                board[0] = temp_stage.processor
                    assert board is not None
                    chunk = current.data[:, start:end]
                    out[:, start:end] = run_pedalboard(board, chunk, SAMPLE_RATE, reset=False)
                return _finalize(AudioBuffer(out))
            except (KeyError, ValueError, TypeError, RuntimeError):
                return self._process_stage(stage, current)

        block = 2 * hop
        pad_in = np.zeros((2, hop + n + hop), dtype=np.float32)
        pad_in[:, hop : hop + n] = current.data
        out_pad = np.zeros_like(pad_in)
        win_acc = np.zeros(pad_in.shape[1], dtype=np.float32)
        k = np.arange(block, dtype=np.float32)
        win = 0.5 - 0.5 * np.cos(2.0 * np.pi * k / float(block))
        center = 0
        temp_stage = None
        while center - hop < n:
            p0 = center  # padded start corresponding to original center-hop
            seg = pad_in[:, p0 : p0 + block]
            if seg.shape[1] < block:
                seg = np.pad(seg, ((0, 0), (0, block - seg.shape[1])))
            idx = min(n - 1, max(0, center))
            overrides = {p: float(v[idx]) for p, v in varying.items()}
            try:
                block_overrides = {**const_overrides, **overrides}
                if temp_stage is None:
                    temp_stage = stage.fresh_stage(block_overrides)
                    temp_stage.enabled = True
                    temp_stage.mix = 1.0  # original stage mix applied once, below
                else:
                    for _rk, _val in block_overrides.items():
                        temp_stage.set_param(str(_rk), float(_val))
                wet_buf = self._process_stage(
                    temp_stage, AudioBuffer(seg.copy()), sidechain_trigger=sidechain_trigger
                )
                wet = wet_buf.data.astype(np.float32)
            except (KeyError, ValueError, TypeError, RuntimeError):
                wet = (
                    stage.process_wet(AudioBuffer(seg.copy()))
                    .pad_or_trim(block)
                    .data.astype(np.float32)
                )
            w = win
            valid_end = min(pad_in.shape[1], p0 + block)
            if valid_end > p0:
                ln = valid_end - p0
                out_pad[:, p0:valid_end] += wet[:, :ln] * w[:ln][np.newaxis, :]
                win_acc[p0:valid_end] += w[:ln]
            center += hop
        denom = np.maximum(win_acc[hop : hop + n], 1e-6)
        result = out_pad[:, hop : hop + n] / denom[np.newaxis, :]
        return _finalize(AudioBuffer(result.astype(np.float32)))

    def _compile_param_curves(
        self,
        param_curves: dict[Any, dict[str, Any]] | None,
        timeline: Timeline | None,
        num_samples: int | None = None,
    ) -> dict[int, dict[str, np.ndarray | float]]:
        compiled: dict[int, dict[str, np.ndarray | float]] = {}
        if param_curves:
            for stage_key, pmap in param_curves.items():
                if not pmap:
                    continue
                idx = self._resolve_stage_index(stage_key)
                slot = compiled.setdefault(idx, {})
                for key, val in pmap.items():
                    if isinstance(val, np.ndarray):
                        slot[key] = val
                    elif isinstance(val, (int, float, np.floating)):
                        slot[key] = np.full(1, float(val), dtype=np.float32)
                    else:
                        slot[key] = np.asarray(val, dtype=np.float32).reshape(-1)
        if self._param_modulations:
            from vibewhl.core.modulation import evaluate_modulator
            from vibewhl.core.timeline import Timeline as _TL

            for entry in self._param_modulations:
                tl = timeline or entry.get("timeline") or _TL(bpm=120.0)
                stage_ref = entry["stage"]
                if isinstance(stage_ref, FXStage):
                    try:
                        idx = self._resolve_stage_index(stage_ref)
                    except IndexError:
                        continue
                    stage = stage_ref
                else:
                    idx = int(stage_ref)
                    if not (0 <= idx < len(self._stages)):
                        continue
                    stage = self._stages[idx]
                if not stage.enabled and stage.param_name(entry["param"]) != "enabled":
                    continue
                source = entry["source"]
                trigger = entry.get("trigger")
                # Determine N from explicit render length, entry override, or source span.
                n = int(num_samples or 0)
                if not n:
                    n = int(entry.get("num_samples") or 0)
                if not n:
                    if hasattr(source, "points"):
                        n = max(1, int(tl.beats_to_samples(max((p.beat for p in source.points), default=1.0))))
                    else:
                        n = max(1, int(tl.bars_to_samples(1.0)))
                raw = evaluate_modulator(source, tl, n, trigger=trigger, target=entry["param"])
                curve = raw.astype(np.float64)
                mode = entry.get("mode", "add")
                base = entry.get("base")
                if base is None:
                    try:
                        base = stage.get_param(entry["param"])
                    except KeyError:
                        base = 0.0
                depth = float(entry.get("depth", 1.0))
                if mode == "replace":
                    vals = float(base) + depth * curve if entry.get("base") is not None else depth * curve
                elif mode == "multiply":
                    vals = float(base) * (1.0 + depth * curve)
                else:
                    vals = float(base) + depth * curve
                if entry.get("min_value") is not None:
                    vals = np.maximum(vals, float(entry["min_value"]))
                if entry.get("max_value") is not None:
                    vals = np.minimum(vals, float(entry["max_value"]))
                compiled.setdefault(idx, {})[entry["param"]] = vals.astype(np.float32)
        return compiled

    def reset(self) -> FXChain:
        """Clear internal DSP state on all Pedalboard plugin stages."""
        for stage in self._stages:
            stage.reset()
        return self

    @staticmethod
    def _is_stage_stream_safe(stage: FXStage) -> tuple[bool, str]:
        """Return ``(is_safe, label)`` for streaming / ``reset=False`` execution."""
        if stage.is_plugin or stage.stream_safe:
            return True, ""
        key = stage.method_name or stage.name
        desc = FX_STAGE_REGISTRY.get(key)
        if desc is not None and desc.stream_safe:
            if key == "stereo_width" and stage.params.get("mono_below_hz") is not None:
                return False, f"{stage.name} (mono_below_hz uses a stateful crossover filter)"
            return True, ""
        return False, stage.name

    def validate_streaming(self, *, allow_stateful_callables: bool = False) -> None:
        """Raise ``NotImplementedError`` if any active stage is unsafe for chunked streaming."""
        if allow_stateful_callables:
            return
        incompatible: list[str] = []
        for stage in self._stages:
            if not stage.enabled or stage.mix <= 0.0:
                continue
            ok, label = self._is_stage_stream_safe(stage)
            if not ok:
                incompatible.append(label)
        if incompatible:
            joined = ", ".join(incompatible)
            raise NotImplementedError(
                f"FXChain streaming mode (reset=False / process_file) does not support "
                f"stateful non-Pedalboard stage(s): {joined}. Use Pedalboard plugin stages, "
                f"certified memoryless stages, or pass allow_stateful_callables=True to opt out."
            )

    def process(
        self,
        buf: AudioBuffer,
        *,
        param_curves: dict[Any, dict[str, Any]] | None = None,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
        reset: bool = True,
        allow_stateful_callables: bool = False,
    ) -> AudioBuffer:
        """Process ``buf`` through all active stages in order.

        ``mix=0.0`` or ``enabled=False`` stages are skipped bit-identically.
        Optional ``param_curves`` maps stage index/name -> parameter -> array for
        block overlap-add parameter modulation. Pass ``reset=False`` to preserve
        Pedalboard plugin DSP state across consecutive chunks.
        """
        if not reset:
            self.validate_streaming(allow_stateful_callables=allow_stateful_callables)
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self._stages:
            return AudioBuffer(buf.data.copy())

        compiled = self._compile_param_curves(param_curves, timeline, buf.num_samples)
        current = AudioBuffer(buf.data.copy())
        pb_batch: list[Any] = []

        def _flush_pb() -> None:
            nonlocal current, pb_batch
            if pb_batch:
                out = run_pedalboard(pb_batch, current.data, SAMPLE_RATE, reset=reset)
                current = AudioBuffer(out).pad_or_trim(current.num_samples)
                pb_batch = []

        for idx, stage in enumerate(self._stages):
            stage_curves = compiled.get(idx)
            has_enabled_mod = bool(
                stage_curves and any(stage.param_name(k) == "enabled" for k in stage_curves)
            )
            has_mix_mod = bool(
                stage_curves
                and any(stage._is_stage_mix_param(stage.param_name(k)) for k in stage_curves)
            )
            if not stage.enabled and not has_enabled_mod:
                continue
            if stage_curves:
                if stage.mix <= 0.0 and not has_mix_mod:
                    continue
                _flush_pb()
                current = self._process_stage_modulated(
                    stage, current, stage_curves, sidechain_trigger=sidechain_trigger
                )
                continue
            if stage.mix <= 0.0:
                continue
            if (
                stage.is_plugin
                and isinstance(stage.processor, Reverb)
                and stage.params.get("mix") is not None
                and float(stage.params["mix"]) <= 0.0
            ):
                continue
            if stage.is_plugin and stage.mix >= 1.0:
                pb_batch.append(stage.processor)
            else:
                _flush_pb()
                current = self._process_stage(
                    stage, current, sidechain_trigger=sidechain_trigger, reset=reset
                )

        _flush_pb()
        return current

    def process_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        chunk_frames: int = SAMPLE_RATE,
        tail_seconds: float = 0.0,
        output_format: str | None = None,
        quality: str | float | None = None,
        allow_stateful_callables: bool = False,
    ) -> Path:
        """Stream an audio file through this chain in bounded memory.

        Reads ``input_path`` in chunks of ``chunk_frames`` samples (resampling to
        48 kHz on the fly), preserves Pedalboard DSP state across chunks with
        ``reset=False`` after the first chunk, optionally flushes trailing
        reverb/delay tails with ``tail_seconds`` of silence, and writes the
        result to ``output_path``.
        """
        if isinstance(chunk_frames, bool) or not isinstance(chunk_frames, int) or chunk_frames <= 0:
            raise ValueError(f"chunk_frames must be a positive integer, got {chunk_frames!r}")
        tail_sec = validate_non_negative("tail_seconds", tail_seconds)

        self.validate_streaming(allow_stateful_callables=allow_stateful_callables)
        self.reset()

        from vibewhl.core.stream import AudioStreamReader, AudioStreamWriter

        out = Path(output_path)
        first_chunk = True
        with (
            AudioStreamReader(input_path, target_sample_rate=SAMPLE_RATE) as reader,
            AudioStreamWriter(
                out,
                sample_rate=SAMPLE_RATE,
                format=output_format,
                quality=quality,
            ) as writer,
        ):
            for chunk in reader.iter_chunks(chunk_frames):
                processed = self.process(
                    chunk,
                    reset=first_chunk,
                    allow_stateful_callables=allow_stateful_callables,
                )
                first_chunk = False
                writer.write(processed)

            remaining_tail = round(tail_sec * SAMPLE_RATE)
            while remaining_tail > 0:
                n = min(chunk_frames, remaining_tail)
                silence = AudioBuffer.silence(n)
                processed = self.process(
                    silence,
                    reset=first_chunk,
                    allow_stateful_callables=allow_stateful_callables,
                )
                first_chunk = False
                writer.write(processed)
                remaining_tail -= n

        return out

    def __call__(
        self,
        buf: AudioBuffer,
        *,
        param_curves: dict[Any, dict[str, Any]] | None = None,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
        reset: bool = True,
        allow_stateful_callables: bool = False,
    ) -> AudioBuffer:
        return self.process(
            buf,
            param_curves=param_curves,
            timeline=timeline,
            sidechain_trigger=sidechain_trigger,
            reset=reset,
            allow_stateful_callables=allow_stateful_callables,
        )


class _ParallelDescriptor:
    """Allow both ``chain.parallel([...])`` and ``FXChain.parallel([...])``."""

    def __get__(self, obj: Any, owner: type[FXChain] | None = None) -> Callable[..., Any]:
        cls = owner or FXChain

        if obj is None:
            def class_parallel(
                chains: Sequence[Any] | None = None,
                weights: Sequence[float] | None = None,
                *,
                enabled: bool = True,
                mix: Annotated[float, Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix for parallel container")] = 1.0,
            ) -> FXChain:
                """Create a new FXChain containing a parallel multi-branch container."""
                return cls()._add_parallel_stage(chains, weights, enabled=enabled, mix=mix)

            return class_parallel

        def instance_parallel(
            chains: Sequence[Any] | None = None,
            weights: Sequence[float] | None = None,
            *,
            enabled: bool = True,
            mix: float = 1.0,
        ) -> FXChain:
            """Append a parallel multi-branch container to this FXChain."""
            return obj._add_parallel_stage(chains, weights, enabled=enabled, mix=mix)

        return instance_parallel

    def __set__(self, obj: Any, value: Any) -> None:  # pragma: no cover
        raise AttributeError("FXChain.parallel is read-only")


_parallel_descriptor = _ParallelDescriptor()
FXChain.parallel = _parallel_descriptor  # type: ignore[assignment]
FXChain.add_parallel = _parallel_descriptor  # type: ignore[attr-defined]
FXChain.split_parallel = _parallel_descriptor  # type: ignore[attr-defined]


class _FrequencySplitDescriptor:
    """Allow both ``chain.frequency_split(...)`` and ``FXChain.frequency_split(...)``."""

    def __get__(self, obj: Any, owner: type[FXChain] | None = None) -> Callable[..., Any]:
        cls = owner or FXChain

        if obj is None:
            def class_frequency_split(
                crossovers: Annotated[
                    Sequence[float],
                    Param(
                        min=20.0,
                        max=20000.0,
                        unit="Hz",
                        description="Strictly ascending crossover frequencies inside (20, 20000) Hz",
                    ),
                ],
                chains: Annotated[
                    Sequence[Any] | None,
                    Param(description="Per-band FXChain, callable, or None"),
                ] = None,
                *,
                weights: Annotated[
                    Sequence[float] | None,
                    Param(description="Per-band linear output gain weights"),
                ] = None,
                mutes: Annotated[
                    Sequence[bool] | None,
                    Param(description="Per-band mute flags"),
                ] = None,
                solos: Annotated[
                    Sequence[bool] | None,
                    Param(description="Per-band solo flags"),
                ] = None,
                linear_phase: Annotated[
                    bool,
                    Param(description="Use zero-phase FFT crossover masks instead of LR4 IIR filters"),
                ] = False,
                width_oct: Annotated[
                    float,
                    Param(
                        min=0.0,
                        unit="octaves",
                        description="Linear-phase FFT crossover transition width in octaves (> 0)",
                    ),
                ] = 0.22,
                enabled: Annotated[
                    bool,
                    Param(description="Enable or bypass the frequency-split stage"),
                ] = True,
                mix: Annotated[
                    float,
                    Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
                ] = 1.0,
                stage_mix: Annotated[
                    float | None,
                    Param(min=0.0, max=1.0, unit="ratio", description="Stage dry/wet mix override"),
                ] = None,
            ) -> FXChain:
                """Create a new FXChain containing a multiband frequency-split rack."""
                return cls()._add_frequency_split_stage(
                    crossovers,
                    chains,
                    weights=weights,
                    mutes=mutes,
                    solos=solos,
                    linear_phase=linear_phase,
                    width_oct=width_oct,
                    enabled=enabled,
                    mix=mix,
                    stage_mix=stage_mix,
                )

            return class_frequency_split

        def instance_frequency_split(
            crossovers: Annotated[
                Sequence[float],
                Param(
                    min=20.0,
                    max=20000.0,
                    unit="Hz",
                    description="Strictly ascending crossover frequencies inside (20, 20000) Hz",
                ),
            ],
            chains: Annotated[
                Sequence[Any] | None,
                Param(description="Per-band FXChain, callable, or None"),
            ] = None,
            *,
            weights: Annotated[
                Sequence[float] | None,
                Param(description="Per-band linear output gain weights"),
            ] = None,
            mutes: Annotated[
                Sequence[bool] | None,
                Param(description="Per-band mute flags"),
            ] = None,
            solos: Annotated[
                Sequence[bool] | None,
                Param(description="Per-band solo flags"),
            ] = None,
            linear_phase: Annotated[
                bool,
                Param(description="Use zero-phase FFT crossover masks instead of LR4 IIR filters"),
            ] = False,
            width_oct: Annotated[
                float,
                Param(
                    min=0.0,
                    unit="octaves",
                    description="Linear-phase FFT crossover transition width in octaves (> 0)",
                ),
            ] = 0.22,
            enabled: Annotated[
                bool,
                Param(description="Enable or bypass the frequency-split stage"),
            ] = True,
            mix: Annotated[
                float,
                Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
            ] = 1.0,
            stage_mix: Annotated[
                float | None,
                Param(min=0.0, max=1.0, unit="ratio", description="Stage dry/wet mix override"),
            ] = None,
        ) -> FXChain:
            """Append a multiband frequency-split rack to this FXChain."""
            return obj._add_frequency_split_stage(
                crossovers,
                chains,
                weights=weights,
                mutes=mutes,
                solos=solos,
                linear_phase=linear_phase,
                width_oct=width_oct,
                enabled=enabled,
                mix=mix,
                stage_mix=stage_mix,
            )

        return instance_frequency_split

    def __set__(self, obj: Any, value: Any) -> None:  # pragma: no cover
        raise AttributeError("FXChain.frequency_split is read-only")


class _MidSideDescriptor:
    """Allow both ``chain.mid_side(...)`` and ``FXChain.mid_side(...)``."""

    def __get__(self, obj: Any, owner: type[FXChain] | None = None) -> Callable[..., Any]:
        cls = owner or FXChain

        if obj is None:
            def class_mid_side(
                mid_chain: Annotated[
                    Any,
                    Param(description="FXChain or callable applied to the Mid channel"),
                ] = None,
                side_chain: Annotated[
                    Any,
                    Param(description="FXChain or callable applied to the Side channel"),
                ] = None,
                *,
                mid_gain_db: Annotated[
                    float,
                    Param(unit="dB", description="Mid channel output gain trim in dB"),
                ] = 0.0,
                side_gain_db: Annotated[
                    float,
                    Param(unit="dB", description="Side channel output gain trim in dB"),
                ] = 0.0,
                enabled: Annotated[
                    bool,
                    Param(description="Enable or bypass the Mid/Side stage"),
                ] = True,
                mix: Annotated[
                    float,
                    Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
                ] = 1.0,
                stage_mix: Annotated[
                    float | None,
                    Param(min=0.0, max=1.0, unit="ratio", description="Stage dry/wet mix override"),
                ] = None,
            ) -> FXChain:
                """Create a new FXChain containing a Mid/Side stereo routing rack."""
                return cls()._add_mid_side_stage(
                    mid_chain,
                    side_chain,
                    mid_gain_db=mid_gain_db,
                    side_gain_db=side_gain_db,
                    enabled=enabled,
                    mix=mix,
                    stage_mix=stage_mix,
                )

            return class_mid_side

        def instance_mid_side(
            mid_chain: Annotated[
                Any,
                Param(description="FXChain or callable applied to the Mid channel"),
            ] = None,
            side_chain: Annotated[
                Any,
                Param(description="FXChain or callable applied to the Side channel"),
            ] = None,
            *,
            mid_gain_db: Annotated[
                float,
                Param(unit="dB", description="Mid channel output gain trim in dB"),
            ] = 0.0,
            side_gain_db: Annotated[
                float,
                Param(unit="dB", description="Side channel output gain trim in dB"),
            ] = 0.0,
            enabled: Annotated[
                bool,
                Param(description="Enable or bypass the Mid/Side stage"),
            ] = True,
            mix: Annotated[
                float,
                Param(min=0.0, max=1.0, unit="ratio", description="Dry/wet mix ratio"),
            ] = 1.0,
            stage_mix: Annotated[
                float | None,
                Param(min=0.0, max=1.0, unit="ratio", description="Stage dry/wet mix override"),
            ] = None,
        ) -> FXChain:
            """Append a Mid/Side stereo routing rack to this FXChain."""
            return obj._add_mid_side_stage(
                mid_chain,
                side_chain,
                mid_gain_db=mid_gain_db,
                side_gain_db=side_gain_db,
                enabled=enabled,
                mix=mix,
                stage_mix=stage_mix,
            )

        return instance_mid_side

    def __set__(self, obj: Any, value: Any) -> None:  # pragma: no cover
        raise AttributeError("FXChain.mid_side is read-only")


FXChain.frequency_split = _FrequencySplitDescriptor()  # type: ignore[attr-defined]
FXChain.mid_side = _MidSideDescriptor()  # type: ignore[attr-defined]


# Keep original unwrapped stage methods for rebuilding parameterized stage processors.
_ORIGINAL_METHODS: dict[str, Callable[..., Any]] = {}


def _build_method_processor(method_name: str, params: dict[str, Any]) -> Any:
    fresh = FXChain()
    if method_name == "parallel":
        fresh._add_parallel_stage(
            params.get("chains"),
            params.get("weights"),
        )
        return fresh._stages[0].processor
    if method_name == "frequency_split":
        fresh._add_frequency_split_stage(
            params["crossovers"],
            params.get("chains"),
            weights=params.get("weights"),
            mutes=params.get("mutes"),
            solos=params.get("solos"),
            linear_phase=bool(params.get("linear_phase", False)),
            width_oct=float(params.get("width_oct", 0.22)),
        )
        return fresh._stages[0].processor
    if method_name == "mid_side":
        fresh._add_mid_side_stage(
            params.get("mid_chain"),
            params.get("side_chain"),
            mid_gain_db=float(params.get("mid_gain_db", 0.0)),
            side_gain_db=float(params.get("side_gain_db", 0.0)),
        )
        return fresh._stages[0].processor
    orig = _ORIGINAL_METHODS[method_name]
    orig(fresh, **params)
    if not fresh._stages:
        raise RuntimeError(f"FXChain.{method_name} did not create a stage")
    return fresh._stages[0].processor


_NON_STAGE_METHODS = {
    "add_plugin",
    "add_stage",
    "process",
    "validate",
    "process_file",
    "reset",
    "validate_streaming",
    "_is_stage_stream_safe",
    "get_stage",
    "set_stage",
    "set_enabled",
    "set_mix",
    "set_stage_param",
    "remove_stage",
    "replace_stage",
    "insert_stage",
    "move_stage",
    "clear_stages",
    "remove_modulation",
    "reorder_stage",
    "reorder",
    "bypass_stage",
    "bypass",
    "inspect",
    "set_stage_enabled",
    "set_stage_mix",
    "configure_stage",
    "modulate_param",
    "modulate",
    "add_param_modulation",
    "automate_param",
    "parallel",
    "add_parallel",
    "split_parallel",
    "stage_method_names",
    "frequency_split",
    "mid_side",
    "stages",
}


def _wrap_stage_methods() -> None:
    for name, attr in list(FXChain.__dict__.items()):
        if name.startswith("_") or name in _NON_STAGE_METHODS:
            continue
        if not inspect.isfunction(attr):
            continue
        _ORIGINAL_METHODS[name] = attr
        sig = inspect.signature(attr)
        has_internal_mix = "mix" in sig.parameters

        def make_wrapper(method_name: str, original: Callable[..., Any], signature: inspect.Signature, has_mix: bool):
            @functools.wraps(original)
            def wrapped(self: FXChain, *args: Any, **kwargs: Any) -> Any:
                enabled = bool(kwargs.pop("enabled", True))
                stage_mix = kwargs.pop("stage_mix", None)
                if "mix" in kwargs and not has_mix and stage_mix is None:
                    stage_mix = kwargs.pop("mix")
                try:
                    bound = signature.bind(self, *args, **kwargs)
                    bound.apply_defaults()
                    params = dict(bound.arguments)
                    params.pop("self", None)
                except TypeError:
                    params = {}
                before = len(self._stages)
                result = original(self, *args, **kwargs)
                for slot in self._stages[before:]:
                    if slot.method_name is None:
                        slot.method_name = method_name
                        slot.name = method_name
                        slot.params = dict(params)
                    if not enabled:
                        slot.enabled = False
                    if stage_mix is not None:
                        slot.mix = float(np.clip(float(stage_mix), 0.0, 1.0))
                return result

            return wrapped

        setattr(FXChain, name, make_wrapper(name, attr, sig, has_internal_mix))


_wrap_stage_methods()

# Read-only allowlist of public fluent FX stage method names safe for preset dispatch.


def _build_method_processor_and_flag(method_name: str, params: dict[str, Any]) -> tuple[Any, bool]:
    fresh = FXChain()
    if method_name == "parallel":
        fresh._add_parallel_stage(
            params.get("chains"),
            params.get("weights"),
        )
        slot = fresh._stages[0]
        return slot.processor, slot.is_plugin
    if method_name == "frequency_split":
        fresh._add_frequency_split_stage(
            params["crossovers"],
            params.get("chains"),
            weights=params.get("weights"),
            mutes=params.get("mutes"),
            solos=params.get("solos"),
            linear_phase=bool(params.get("linear_phase", False)),
            width_oct=float(params.get("width_oct", 0.22)),
        )
        slot = fresh._stages[0]
        return slot.processor, slot.is_plugin
    if method_name == "mid_side":
        fresh._add_mid_side_stage(
            params.get("mid_chain"),
            params.get("side_chain"),
            mid_gain_db=float(params.get("mid_gain_db", 0.0)),
            side_gain_db=float(params.get("side_gain_db", 0.0)),
        )
        slot = fresh._stages[0]
        return slot.processor, slot.is_plugin
    orig = _ORIGINAL_METHODS[method_name]
    orig(fresh, **params)
    if not fresh._stages:
        raise RuntimeError(f"FXChain.{method_name} did not create a stage")
    slot = fresh._stages[0]
    return slot.processor, slot.is_plugin


def _make_stage_factory(stage_name: str) -> Callable[[dict[str, Any]], tuple[Any, bool]]:
    def _factory(params: dict[str, Any]) -> tuple[Any, bool]:
        return _build_method_processor_and_flag(stage_name, params)

    return _factory


_BUILTIN_STAGE_SPECS: tuple[dict[str, Any], ...] = (
    {'name': 'highpass', 'defaults': {'cutoff_hz': 80.0}, 'param_ranges': {'cutoff_hz': (10.0, 20000.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz'}, 'category': 'filter', 'tags': ('eq', 'filter'), 'description': 'High-pass filter removing sub-bass rumble below cutoff_hz.', 'stream_safe': True},
    {'name': 'lowpass', 'defaults': {'cutoff_hz': 16000.0}, 'param_ranges': {'cutoff_hz': (20.0, 22000.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz'}, 'category': 'filter', 'tags': ('eq', 'filter'), 'description': 'Low-pass filter rolling off highs above cutoff_hz.', 'stream_safe': True},
    {'name': 'peak_eq', 'defaults': {'q': 1.0}, 'param_ranges': {'cutoff_hz': (20.0, 20000.0), 'gain_db': (-24.0, 24.0), 'q': (0.1, 20.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz', 'gain': 'gain_db'}, 'category': 'eq', 'tags': ('eq',), 'description': 'Parametric peaking EQ bell filter.', 'stream_safe': True},
    {'name': 'low_shelf', 'defaults': {'q': 0.707}, 'param_ranges': {'cutoff_hz': (20.0, 20000.0), 'gain_db': (-24.0, 24.0), 'q': (0.1, 10.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz', 'gain': 'gain_db'}, 'category': 'eq', 'tags': ('eq',), 'description': 'Low-shelving EQ filter.', 'stream_safe': True},
    {'name': 'high_shelf', 'defaults': {'q': 0.707}, 'param_ranges': {'cutoff_hz': (20.0, 20000.0), 'gain_db': (-24.0, 24.0), 'q': (0.1, 10.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz', 'gain': 'gain_db'}, 'category': 'eq', 'tags': ('eq',), 'description': 'High-shelving EQ filter.', 'stream_safe': True},
    {'name': 'eq3', 'defaults': {'low_db': 0.0, 'mid_db': 0.0, 'high_db': 0.0, 'low_hz': 250.0, 'high_hz': 3500.0}, 'param_ranges': {'low_db': (-24.0, 24.0), 'mid_db': (-24.0, 24.0), 'high_db': (-24.0, 24.0), 'low_hz': (20.0, 2000.0), 'high_hz': (1000.0, 16000.0)}, 'param_aliases': {'low': 'low_db', 'mid': 'mid_db', 'high': 'high_db'}, 'category': 'eq', 'tags': ('eq',), 'description': '3-band EQ with adjustable crossover points.'},
    {'name': 'compressor', 'defaults': {'threshold_db': -18.0, 'ratio': 3.5, 'attack_ms': 8.0, 'release_ms': 90.0}, 'param_ranges': {'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'attack_ms': (0.1, 200.0), 'release_ms': (5.0, 2000.0)}, 'param_aliases': {'threshold': 'threshold_db', 'ratio': 'ratio', 'attack': 'attack_ms', 'release': 'release_ms'}, 'category': 'dynamics', 'tags': ('dynamics', 'compressor'), 'description': 'Dynamic range compressor.', 'stream_safe': True},
    {'name': 'chorus', 'defaults': {'rate_hz': 1.0, 'depth': 0.2, 'mix': 0.2}, 'param_ranges': {'rate_hz': (0.05, 10.0), 'depth': (0.0, 1.0), 'mix': (0.0, 1.0)}, 'category': 'modulation', 'tags': ('modulation',), 'description': 'Stereo modulated chorus.', 'has_internal_mix': True, 'stream_safe': True},
    {'name': 'delay', 'defaults': {'delay_seconds': 0.25, 'feedback': 0.25, 'mix': 0.15}, 'param_ranges': {'delay_seconds': (0.0, 10.0), 'feedback': (0.0, 0.99), 'mix': (0.0, 1.0)}, 'param_aliases': {'time': 'delay_seconds', 'delay': 'delay_seconds', 'wet': 'mix'}, 'category': 'delay', 'tags': ('delay', 'echo'), 'description': 'Stereo feedback delay.', 'has_internal_mix': True, 'stream_safe': True},
    {'name': 'reverb', 'defaults': {'room_size': 0.5, 'damping': 0.5, 'wet_level': 0.25, 'dry_level': 0.85, 'width': 1.0}, 'param_ranges': {'room_size': (0.0, 1.0), 'damping': (0.0, 1.0), 'wet_level': (0.0, 1.0), 'dry_level': (0.0, 1.0), 'width': (0.0, 1.0)}, 'param_aliases': {'wet': 'wet_level', 'dry': 'dry_level', 'room': 'room_size', 'size': 'room_size', 'damp': 'damping', 'width': 'width'}, 'category': 'reverb', 'tags': ('reverb', 'space'), 'description': 'Algorithmic Freeverb-style stereo reverb.', 'stream_safe': True},
    {'name': 'distortion', 'defaults': {'drive_db': 12.0}, 'param_ranges': {'drive_db': (0.0, 60.0)}, 'param_aliases': {'drive': 'drive_db', 'gain': 'drive_db'}, 'category': 'distortion', 'tags': ('distortion',), 'description': 'Hyperbolic tangent overdrive distortion.', 'stream_safe': True},
    {'name': 'gain', 'defaults': {'gain_db': 0.0}, 'param_ranges': {'gain_db': (-60.0, 36.0)}, 'param_aliases': {'gain': 'gain_db'}, 'category': 'utility', 'tags': ('level',), 'description': 'Linear output gain trim in dB.', 'stream_safe': True},
    {'name': 'pitch_shift', 'defaults': {'semitones': 0.0, 'formant_shift': None, 'algorithm': 'pedalboard'}, 'param_ranges': {'semitones': (-24.0, 24.0), 'formant_shift': (-24.0, 24.0)}, 'param_aliases': {'pitch': 'semitones'}, 'category': 'pitch', 'tags': ('pitch', 'formant'), 'description': 'Pitch shifter in semitones with optional formant preservation and algorithm selection.', 'stream_safe': True},
    {'name': 'de_esser', 'defaults': {'freq_hz': 6500.0, 'threshold_db': -24.0, 'ratio': 6.0, 'attack_ms': 2.0, 'release_ms': 40.0}, 'param_ranges': {'freq_hz': (2000.0, 12000.0), 'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'attack_ms': (0.5, 50.0), 'release_ms': (5.0, 250.0)}, 'param_aliases': {'freq': 'freq_hz', 'threshold': 'threshold_db'}, 'category': 'dynamics', 'tags': ('dynamics', 'de-esser'), 'description': 'Split-band Faust de-esser attenuating sibilance while preserving low/mid body.'},
    {'name': 'convolution_reverb', 'defaults': {'preset': 'concert_hall', 'wet': 0.28, 'dry': 1.0, 'rt60_sec': None, 'pre_delay_ms': None, 'hp_hz': 250.0, 'lp_hz': 7500.0, 'ir_path': None, 'ir_name': None, 'true_stereo': True}, 'param_ranges': {'wet': (0.0, 2.0), 'dry': (0.0, 2.0), 'rt60_sec': (0.1, 20.0), 'pre_delay_ms': (0.0, 250.0), 'hp_hz': (20.0, 20000.0), 'lp_hz': (100.0, 22000.0)}, 'param_aliases': {'rt60': 'rt60_sec', 'pre_delay': 'pre_delay_ms', 'highpass': 'hp_hz', 'lowpass': 'lp_hz', 'ir': 'ir_path'}, 'category': 'reverb', 'tags': ('reverb', 'space', 'convolution'), 'description': 'True stereo convolution reverb with Abbey Road wet-return filtering.'},
    {'name': 'mono_below', 'defaults': {'cutoff_hz': 120.0}, 'param_ranges': {'cutoff_hz': (20.0, 500.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz'}, 'category': 'stereo', 'tags': ('mono', 'bass'), 'description': 'Collapse low frequencies below cutoff_hz to mono for tight sub phase coherence.'},
    {'name': 'stereo_width', 'defaults': {'width': 1.2}, 'param_ranges': {'width': (0.0, 2.5)}, 'category': 'stereo', 'tags': ('width',), 'description': 'Adjust Mid/Side stereo width (0.0=mono, 1.0=original, 1.5=wide).', 'stream_safe': True},
    {'name': 'saturate', 'defaults': {'drive_db': 6.0, 'mix': 0.35}, 'param_ranges': {'drive_db': (0.0, 36.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'drive': 'drive_db'}, 'category': 'distortion', 'tags': ('saturation',), 'description': 'Warm analog soft-clipping saturation with dry/wet blend.', 'has_internal_mix': True},
    {'name': 'ping_pong_delay', 'defaults': {'delay_seconds': 0.375, 'feedback': 0.32, 'mix': 0.22, 'hp_hz': 300.0, 'lp_hz': 5500.0}, 'param_ranges': {'delay_seconds': (0.01, 4.0), 'feedback': (0.0, 0.95), 'mix': (0.0, 1.0), 'hp_hz': (20.0, 10000.0), 'lp_hz': (200.0, 22000.0)}, 'param_aliases': {'fb': 'feedback', 'time': 'delay_seconds'}, 'category': 'delay', 'tags': ('delay', 'echo'), 'description': 'Filtered stereo ping-pong delay.', 'has_internal_mix': True},
    {'name': 'tempo_delay', 'defaults': {'note': '8n.', 'bpm': 120.0, 'feedback': 0.35, 'ping_pong': True, 'mix': 0.25}, 'param_ranges': {'bpm': (20.0, 300.0), 'feedback': (0.0, 0.95), 'mix': (0.0, 1.0)}, 'param_aliases': {'fb': 'feedback'}, 'category': 'delay', 'tags': ('delay', 'echo', 'tempo-synced'), 'description': 'Tempo-synced delay using vibewhl note notation.', 'has_internal_mix': True},
    {'name': 'phaser', 'defaults': {'rate_hz': 0.5, 'depth': 0.6, 'feedback': 0.35, 'mix': 0.5}, 'param_ranges': {'rate_hz': (0.05, 10.0), 'depth': (0.0, 1.0), 'feedback': (-0.95, 0.95), 'mix': (0.0, 1.0)}, 'param_aliases': {'rate': 'rate_hz'}, 'category': 'modulation', 'tags': ('modulation',), 'description': 'Sweeping notch phaser.', 'has_internal_mix': True, 'stream_safe': True},
    {'name': 'bitcrusher', 'defaults': {'bits': 8.0, 'sample_rate_div': 1, 'mix': 0.5}, 'param_ranges': {'bits': (1.0, 24.0), 'sample_rate_div': (1.0, 64.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'bit_depth': 'bits', 'sample_rate': 'sample_rate_div'}, 'category': 'distortion', 'tags': ('lofi', 'bitcrush'), 'description': 'Bit-depth and sample-rate crusher.', 'has_internal_mix': True},
    {'name': 'tremolo', 'defaults': {'rate_hz': 4.0, 'depth': 0.5, 'stereo_phase_deg': 0.0}, 'param_ranges': {'rate_hz': (0.1, 30.0), 'depth': (0.0, 1.0), 'stereo_phase_deg': (0.0, 360.0)}, 'param_aliases': {'rate': 'rate_hz'}, 'category': 'modulation', 'tags': ('modulation', 'tremolo'), 'description': 'Amplitude tremolo.'},
    {'name': 'flanger', 'defaults': {'rate_hz': 0.4, 'depth_ms': 3.0, 'delay_ms': 2.0, 'feedback': 0.35, 'mix': 0.5}, 'param_ranges': {'rate_hz': (0.05, 10.0), 'depth_ms': (0.1, 15.0), 'delay_ms': (0.1, 20.0), 'feedback': (-0.95, 0.95), 'mix': (0.0, 1.0)}, 'param_aliases': {'rate': 'rate_hz'}, 'category': 'modulation', 'tags': ('modulation',), 'description': 'Stereo flanger.', 'has_internal_mix': True},
    {'name': 'lofi', 'defaults': {'wow': 0.35, 'tone': 0.45, 'noise': 0.15, 'mix': 1.0, 'seed': 24301}, 'param_ranges': {'wow': (0.0, 1.0), 'tone': (0.0, 1.0), 'noise': (0.0, 1.0), 'mix': (0.0, 1.0)}, 'category': 'distortion', 'tags': ('lofi',), 'description': 'Vintage tape wobble, band-limiting, and vinyl noise.', 'has_internal_mix': True},
    {'name': 'resonant_filter', 'defaults': {'mode': 'lowpass', 'cutoff_hz': 1200.0, 'q': 1.5}, 'param_ranges': {'cutoff_hz': (20.0, 20000.0), 'q': (0.2, 20.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'frequency': 'cutoff_hz', 'cutoff_frequency_hz': 'cutoff_hz'}, 'category': 'filter', 'tags': ('filter',), 'description': 'Resonant LP/HP/BP filter.'},
    {'name': 'bass_booster', 'defaults': {'freq_hz': 100.0, 'gain_db': 6.0, 'ratio': 2.0}, 'param_ranges': {'freq_hz': (30.0, 300.0), 'gain_db': (0.0, 18.0), 'ratio': (1.0, 10.0)}, 'param_aliases': {'freq': 'freq_hz', 'gain': 'gain_db'}, 'category': 'eq', 'tags': ('eq', 'bass'), 'description': 'Low-band harmonic bass booster.'},
    {'name': 'waveshaper', 'defaults': {'drive': 0.5, 'mode': 'tanh', 'mix': 1.0}, 'param_ranges': {'drive': (0.0, 10.0), 'mix': (0.0, 1.0)}, 'category': 'distortion', 'tags': ('waveshaping',), 'description': 'Non-linear waveshaper distortion.', 'has_internal_mix': True},
    {'name': 'slew_distortion', 'defaults': {'max_slew': 0.15, 'drive': 1.5, 'mix': 1.0}, 'param_ranges': {'max_slew': (0.005, 1.0), 'drive': (0.1, 10.0), 'mix': (0.0, 1.0)}, 'category': 'distortion', 'tags': ('slew',), 'description': 'Slew-rate limiter distortion.', 'has_internal_mix': True},
    {'name': 'lomm', 'defaults': {'depth': 0.5, 'low_hz': 200.0, 'high_hz': 2500.0, 'up_ratio': 4.0, 'down_ratio': 4.0}, 'param_ranges': {'depth': (0.0, 1.0), 'low_hz': (40.0, 1000.0), 'high_hz': (800.0, 12000.0), 'up_ratio': (1.0, 12.0), 'down_ratio': (1.0, 12.0)}, 'category': 'dynamics', 'tags': ('loudness', 'multiband'), 'description': '3-band upward/downward multiband dynamics (OTT-style).'},
    {'name': 'dispersion', 'defaults': {'freq_hz': 800.0, 'stages': 8, 'amount': 0.7}, 'param_ranges': {'freq_hz': (40.0, 12000.0), 'stages': (1.0, 32.0), 'amount': (0.0, 1.0)}, 'category': 'filter', 'tags': ('allpass',), 'description': 'Cascaded allpass phase disperser.'},
    {'name': 'frequency_shifter', 'defaults': {'shift_hz': 5.0, 'mix': 0.5}, 'param_ranges': {'shift_hz': (-2000.0, 2000.0), 'mix': (0.0, 1.0)}, 'category': 'pitch', 'tags': ('pitch',), 'description': 'Single-sideband Hilbert frequency shifter.', 'has_internal_mix': True},
    {'name': 'stereo_matrix', 'defaults': {'ll': 1.0, 'lr': 0.0, 'rl': 0.0, 'rr': 1.0}, 'param_ranges': {'ll': (-2.0, 2.0), 'lr': (-2.0, 2.0), 'rl': (-2.0, 2.0), 'rr': (-2.0, 2.0)}, 'category': 'stereo', 'tags': ('matrix',), 'description': '2x2 stereo channel routing matrix.', 'stream_safe': True},
    {'name': 'multitap_echo', 'defaults': {'taps_ms': (120.0, 240.0, 360.0), 'gains': (0.5, 0.35, 0.2), 'mix': 0.3}, 'param_ranges': {'mix': (0.0, 1.0)}, 'category': 'delay', 'tags': ('delay', 'echo'), 'description': 'Multi-tap stereo delay.', 'has_internal_mix': True},
    {'name': 'auto_pan', 'defaults': {'bpm': None, 'note': '2n', 'rate_hz': None, 'depth': 0.85, 'phase_deg': 0.0}, 'param_ranges': {'bpm': (20.0, 300.0), 'rate_hz': (0.05, 20.0), 'depth': (0.0, 1.0), 'phase_deg': (0.0, 360.0)}, 'category': 'modulation', 'tags': ('pan', 'automation'), 'description': 'Tempo-synced stereo pendulum auto-panner.'},
    {'name': 'tape_stop', 'defaults': {'start_sec': None, 'duration_sec': None, 'start_beat': None, 'duration_beats': None, 'timeline': None, 'curve': 2.0, 'mute_after': False, 'silence_after_beats': 0.0, 'silence_after_sec': 0.0}, 'param_ranges': {'curve': (0.25, 8.0)}, 'category': 'timing', 'tags': ('tape', 'pitch'), 'description': 'Vinyl brake / tape power-off pitch-down halt.'},
    {'name': 'stutter_glitch', 'defaults': {'slice_note': '16n', 'accelerate': False, 'bits': 6.0, 'sample_rate_div': 4, 'mix': 1.0}, 'param_ranges': {'bits': (1.0, 24.0), 'sample_rate_div': (1.0, 64.0), 'mix': (0.0, 1.0)}, 'category': 'timing', 'tags': ('glitch', 'stutter'), 'description': 'Glitch / bitcrush stutter fill within a beat window.', 'has_internal_mix': True},
    {'name': 'trance_gate', 'defaults': {'note': '16n', 'duty': 0.55, 'depth': 1.0, 'attack_ms': 1.5, 'release_ms': 3.5, 'pattern': None}, 'param_ranges': {'bpm': (20.0, 300.0), 'duty': (0.05, 1.0), 'depth': (0.0, 1.0), 'attack_ms': (0.1, 50.0), 'release_ms': (0.1, 100.0)}, 'category': 'timing', 'tags': ('gate', 'tempo-synced'), 'description': 'Tempo-synced rhythmic gate/chopper.'},
    {'name': 'automated_filter', 'defaults': {'mode': 'highpass', 'high_cutoff_lane': None, 'mix_lane': None, 'q': 1.6, 'order': 2, 'hop': 512}, 'param_ranges': {'q': (0.2, 20.0), 'order': (1.0, 8.0), 'hop': (32.0, 4096.0)}, 'category': 'filter', 'tags': ('filter', 'automation'), 'description': 'Click-free time-varying LP/HP/BP filter sweep driven by AutomationLane(s).'},
    {'name': 'hard_cut', 'defaults': {'cut_sec': None, 'cut_beat': None, 'timeline': None, 'fade_ms': 15.0}, 'param_ranges': {'fade_ms': (0.0, 500.0)}, 'category': 'timing', 'tags': ('gate', 'silence'), 'description': 'Abruptly mute audio (including all reverb/delay tails) to exact digital silence.'},
    {'name': 'windowed', 'defaults': {'fade_ms': 10.0}, 'param_ranges': {'fade_ms': (0.0, 500.0)}, 'category': 'utility', 'tags': ('window', 'timing'), 'description': 'Apply an FXChain or callable only within [start_beat, end_beat).'},
    {'name': 'dynamic_eq', 'defaults': {'freq_hz': 3200.0, 'q': 1.4, 'threshold_db': -24.0, 'max_cut_db': 5.0, 'ratio': 3.0, 'attack_ms': 8.0, 'release_ms': 90.0, 'trigger': None}, 'param_ranges': {'freq_hz': (20.0, 20000.0), 'q': (0.2, 16.0), 'threshold_db': (-60.0, 0.0), 'max_cut_db': (0.0, 24.0), 'ratio': (1.0, 20.0), 'attack_ms': (0.5, 200.0), 'release_ms': (5.0, 2000.0)}, 'param_aliases': {'freq': 'freq_hz', 'cutoff': 'freq_hz', 'frequency': 'freq_hz', 'threshold': 'threshold_db', 'attack': 'attack_ms', 'release': 'release_ms', 'max_cut': 'max_cut_db'}, 'category': 'eq', 'tags': ('eq', 'dynamics'), 'description': 'Dynamic EQ attenuating a target band when energy exceeds threshold_db.', 'supports_sidechain_context': True, 'sidechain_param': 'trigger'},
    {'name': 'transient_shaper', 'defaults': {'attack': 0.35, 'sustain': 0.0, 'ceiling_db': None}, 'param_ranges': {'attack': (-1.0, 1.0), 'sustain': (-1.0, 1.0), 'ceiling_db': (-24.0, 0.0)}, 'category': 'dynamics', 'tags': ('transient', 'attack', 'sustain'), 'description': 'Level-independent differential-envelope transient shaper.'},
    {'name': 'console_strip', 'defaults': {'hpf_hz': 20.0, 'lpf_hz': 20000.0, 'low_db': 0.0, 'low_mid_db': 0.0, 'high_mid_db': 0.0, 'high_db': 0.0, 'low_hz': 80.0, 'low_mid_hz': 250.0, 'high_mid_hz': 2500.0, 'high_hz': 10000.0, 'low_mid_q': 0.9, 'high_mid_q': 1.1, 'threshold_db': -18.0, 'ratio': 2.0, 'attack_ms': 10.0, 'release_ms': 100.0, 'knee_db': 6.0, 'makeup_db': 0.0, 'warmth': 0.0, 'mix': 1.0}, 'param_ranges': {'hpf_hz': (20.0, 2000.0), 'lpf_hz': (1000.0, 20000.0), 'low_db': (-18.0, 18.0), 'low_mid_db': (-18.0, 18.0), 'high_mid_db': (-18.0, 18.0), 'high_db': (-18.0, 18.0), 'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'attack_ms': (0.1, 200.0), 'release_ms': (10.0, 2000.0), 'knee_db': (0.0, 24.0), 'makeup_db': (-12.0, 24.0), 'warmth': (-1.0, 1.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'hpf': 'hpf_hz', 'lpf': 'lpf_hz', 'threshold': 'threshold_db', 'ratio': 'ratio'}, 'category': 'channel-strip', 'tags': ('console', 'eq', 'compressor', 'warmth'), 'description': 'Clean-room SSL/Harrison-style channel/bus strip.', 'has_internal_mix': True},
    {'name': 'optical_leveler', 'defaults': {'threshold_db': -18.0, 'ratio': 3.0, 'attack_ms': 10.0, 'release_ms': 120.0, 'slow_release_ms': 1500.0, 'makeup_db': 0.0, 'mode': 'compress', 'mix': 1.0, 'harmonics': 0.15}, 'param_ranges': {'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'attack_ms': (1.0, 100.0), 'release_ms': (20.0, 1000.0), 'slow_release_ms': (200.0, 5000.0), 'makeup_db': (-12.0, 24.0), 'mix': (0.0, 1.0), 'harmonics': (0.0, 1.0)}, 'param_aliases': {'threshold': 'threshold_db', 'attack': 'attack_ms', 'release': 'release_ms'}, 'category': 'dynamics', 'tags': ('compressor', 'limiter', 'optical', 'program-dependent'), 'description': 'Program-dependent LA-2A-style optical leveler.', 'has_internal_mix': True},
    {'name': 'multiband_saturator', 'defaults': {'crossover_hz': (120.0, 800.0, 4000.0), 'style': 'tube', 'drive_db': 6.0, 'mix': 1.0, 'oversample': 4, 'auto_gain': True}, 'param_ranges': {'drive_db': (0.0, 36.0), 'mix': (0.0, 1.0), 'oversample': (1.0, 8.0)}, 'param_aliases': {'drive': 'drive_db', 'mode': 'style'}, 'category': 'distortion', 'tags': ('multiband', 'saturation', 'crossover', 'oversampling'), 'description': '4-band Linkwitz-Riley crossover saturator with soxr oversampling.', 'has_internal_mix': True},
    {'name': 'shimmer_reverb', 'defaults': {'preset': 'shimmer', 'wet': 0.35, 'dry': 1.0, 'rt60_sec': 4.0, 'shift_semitones': 12.0, 'feedback': 0.55, 'hp_hz': 180.0, 'lp_hz': 8500.0}, 'param_ranges': {'wet': (0.0, 2.0), 'dry': (0.0, 2.0), 'rt60_sec': (0.5, 20.0), 'shift_semitones': (-24.0, 24.0), 'feedback': (0.0, 0.95), 'hp_hz': (20.0, 10000.0), 'lp_hz': (200.0, 22000.0)}, 'param_aliases': {'wet': 'wet', 'dry': 'dry', 'rt60': 'rt60_sec', 'shift': 'shift_semitones', 'fb': 'feedback'}, 'category': 'reverb', 'tags': ('reverb', 'shimmer', 'supermassive', 'pitch-shifted'), 'description': 'Shimmer / supermassive lush pitch-shifted feedback reverb.'},
    {'name': 'supermassive_reverb', 'defaults': {'preset': 'supermassive', 'wet': 0.35, 'dry': 1.0, 'rt60_sec': 8.0, 'shift_semitones': 12.0, 'feedback': 0.55, 'hp_hz': 180.0, 'lp_hz': 8500.0}, 'param_ranges': {'wet': (0.0, 2.0), 'dry': (0.0, 2.0), 'rt60_sec': (0.5, 30.0), 'shift_semitones': (-24.0, 24.0), 'feedback': (0.0, 0.95), 'hp_hz': (20.0, 10000.0), 'lp_hz': (200.0, 22000.0)}, 'param_aliases': {'wet': 'wet', 'dry': 'dry', 'rt60': 'rt60_sec', 'shift': 'shift_semitones', 'fb': 'feedback'}, 'category': 'reverb', 'tags': ('reverb', 'supermassive', 'shimmer'), 'description': 'Supermassive wall-of-sound shimmer reverb.'},
    {'name': 'future_bass_wobble', 'defaults': {'q': 1.1, 'hop': 64}, 'param_ranges': {'q': (0.2, 20.0), 'hop': (16.0, 1024.0)}, 'category': 'filter', 'tags': ('filter', 'wobble', 'lfo', 'future-bass'), 'description': 'Tempo-synced future-bass LFO lowpass wobble filter.'},
    {'name': 'sidechain_duck', 'defaults': {'trigger': None, 'threshold_db': -24.0, 'ratio': 6.0, 'attack_ms': 5.0, 'release_ms': 120.0}, 'param_ranges': {'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'attack_ms': (0.5, 200.0), 'release_ms': (10.0, 1000.0)}, 'param_aliases': {'threshold': 'threshold_db', 'attack': 'attack_ms', 'release': 'release_ms'}, 'category': 'routing', 'tags': ('routing', 'sidechain', 'ducking', 'dynamics'), 'description': 'Duck audio using an explicit trigger or sidechain_trigger context.', 'supports_sidechain_context': True, 'sidechain_param': 'trigger'},
    {'name': 'parallel_saturate', 'defaults': {'drive_db': 14.0, 'mix': 0.25}, 'param_ranges': {'drive_db': (0.0, 60.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'drive': 'drive_db'}, 'category': 'routing', 'tags': ('routing', 'parallel', 'saturation'), 'description': 'Blend unity-RMS soft-clipped parallel saturation back into the signal.', 'has_internal_mix': True},
    {'name': 'dynamic_vocal_pocket', 'defaults': {'vocal': None, 'threshold_db': -24.0, 'ratio': 3.0, 'attack_ms': 10.0, 'release_ms': 140.0}, 'param_ranges': {'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'attack_ms': (0.5, 200.0), 'release_ms': (10.0, 1000.0)}, 'param_aliases': {'threshold': 'threshold_db', 'attack': 'attack_ms', 'release': 'release_ms'}, 'category': 'routing', 'tags': ('routing', 'sidechain', 'vocal', 'ducking'), 'description': 'Gently duck an instrumental bus whenever a vocal key buffer is active.', 'supports_sidechain_context': True, 'sidechain_param': 'vocal'},
    {'name': 'multiband_sidechain_duck', 'defaults': {'trigger': None, 'threshold_db': -24.0, 'ratio': 4.0, 'max_depth_db': 9.0, 'attack_ms': 3.0, 'release_ms': 95.0, 'low_hz': None, 'high_hz': None, 'key_hp_hz': None, 'key_lp_hz': None}, 'param_ranges': {'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'max_depth_db': (0.0, 36.0), 'attack_ms': (0.5, 200.0), 'release_ms': (10.0, 1000.0), 'low_hz': (20.0, 20000.0), 'high_hz': (20.0, 20000.0), 'key_hp_hz': (20.0, 20000.0), 'key_lp_hz': (20.0, 20000.0)}, 'param_aliases': {'threshold': 'threshold_db', 'attack': 'attack_ms', 'release': 'release_ms'}, 'category': 'routing', 'tags': ('routing', 'sidechain', 'multiband', 'ducking'), 'description': 'Full-band or multiband envelope-follower sidechain ducker.', 'supports_sidechain_context': True, 'sidechain_param': 'trigger'},
    {'name': 'master_bus', 'defaults': {'target_lufs': -10.5, 'ceiling_dbtp': -1.0, 'tolerance_lufs': 0.15, 'max_iters': 16, 'look': None}, 'param_ranges': {'target_lufs': (-24.0, -3.0), 'ceiling_dbtp': (-6.0, 0.0), 'tolerance_lufs': (0.05, 1.0), 'max_iters': (1.0, 64.0)}, 'category': 'mastering', 'tags': ('mastering', 'loudness', 'limiter'), 'description': 'Iterative LUFS + 4x oversampled true-peak mastering bus.'},
    {'name': 'ducked_dark_echo', 'defaults': {'bpm': 120.0, 'note': '4n', 'feedback': 0.35, 'mix': 0.25, 'hp_hz': 280.0, 'lp_hz': 6000.0, 'duck_amount': 0.4, 'wet_only': False}, 'param_ranges': {'bpm': (20.0, 300.0), 'feedback': (0.0, 0.95), 'mix': (0.0, 1.0), 'hp_hz': (20.0, 10000.0), 'lp_hz': (200.0, 22000.0), 'duck_amount': (0.0, 0.85)}, 'param_aliases': {'fb': 'feedback', 'duck': 'duck_amount'}, 'category': 'delay', 'tags': ('delay', 'echo', 'ducked', 'tempo-synced'), 'description': 'Tempo-synced dark filtered ping-pong echo that ducks cleanly under the dry signal.', 'has_internal_mix': True},
    {'name': 'de_harsh_eq', 'defaults': {'harsh_cut_db': -3.0, 'mud_cut_db': -1.8, 'cymbal_tame_db': -2.0}, 'param_ranges': {'harsh_cut_db': (-18.0, 6.0), 'mud_cut_db': (-18.0, 6.0), 'cymbal_tame_db': (-18.0, 6.0)}, 'category': 'eq', 'tags': ('eq', 'anti-harshness', 'de-harsh'), 'description': 'Studio anti-harshness EQ carving 300 Hz mud, 2.8 kHz fatigue, and 9.5 kHz fizz.'},
    {'name': 'parallel', 'defaults': {'chains': (), 'weights': None, 'enabled': True, 'mix': 1.0}, 'param_ranges': {'mix': (0.0, 1.0)}, 'category': 'routing', 'tags': ('parallel', 'split', 'patcher'), 'description': 'Parallel multi-chain FX container with linear branch weights.', 'has_internal_mix': True},
    {'name': 'frequency_split', 'defaults': {'crossovers_hz': (200.0, 4000.0), 'bands': (), 'phase': 'minimum', 'taps': 1025, 'width_oct': 0.22, 'mix': 1.0, 'stage_mix': None}, 'param_ranges': {'mix': (0.0, 1.0), 'stage_mix': (0.0, 1.0)}, 'category': 'routing', 'tags': ('multiband', 'crossover', 'split', 'lr4', 'linear-phase'), 'description': 'Multiband frequency-split FX rack with LR4 or linear-phase crossovers.', 'has_internal_mix': True},
    {'name': 'mid_side', 'defaults': {'mid': None, 'side': None, 'mid_gain_db': 0.0, 'side_gain_db': 0.0, 'mix': 1.0, 'stage_mix': None}, 'param_ranges': {'mid_gain_db': (-24.0, 24.0), 'side_gain_db': (-24.0, 24.0), 'mix': (0.0, 1.0), 'stage_mix': (0.0, 1.0)}, 'category': 'routing', 'tags': ('mid-side', 'stereo', 'split'), 'description': 'Mid/Side stereo matrix FX rack with independent mid and side chains.', 'has_internal_mix': True},
    {'name': 'spectral_denoise', 'defaults': {'noise_profile': None, 'reduction_db': 12.0, 'floor_db': -24.0, 'smoothing': 0.6, 'n_fft': 2048, 'hop_length': 512, 'mix': 1.0}, 'param_ranges': {'reduction_db': (0.0, 48.0), 'floor_db': (-60.0, 0.0), 'smoothing': (0.0, 0.98), 'n_fft': (256.0, 16384.0), 'hop_length': (32.0, 8192.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'reduction': 'reduction_db', 'floor': 'floor_db', 'smooth': 'smoothing'}, 'category': 'restoration', 'tags': ('restoration', 'denoise', 'noise-reduction', 'spectral'), 'description': 'STFT Wiener-style broadband spectral denoiser with explicit or automatic noise-floor estimation.', 'has_internal_mix': True},
    {'name': 'de_hum', 'defaults': {'base_hz': 60.0, 'harmonics': 5, 'q': 35.0, 'depth_db': 24.0, 'mix': 1.0}, 'param_ranges': {'base_hz': (20.0, 500.0), 'harmonics': (1.0, 16.0), 'q': (2.0, 120.0), 'depth_db': (0.0, 60.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'freq': 'base_hz', 'freq_hz': 'base_hz', 'depth': 'depth_db'}, 'category': 'restoration', 'tags': ('restoration', 'hum', 'notch', 'mains'), 'description': 'Cascaded narrow-Q IIR notch filter bank removing 50/60 Hz mains hum and harmonics.', 'has_internal_mix': True},
    {'name': 'de_click', 'defaults': {'sensitivity': 0.5, 'max_click_ms': 2.0, 'mix': 1.0}, 'param_ranges': {'sensitivity': (0.0, 1.0), 'max_click_ms': (0.1, 20.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'max_ms': 'max_click_ms'}, 'category': 'restoration', 'tags': ('restoration', 'de-click', 'impulse', 'vinyl'), 'description': 'Impulse click/pop detector and cubic Hermite interpolator preserving musical transients.', 'has_internal_mix': True},
    {'name': 'de_reverb', 'defaults': {'amount': 0.5, 'decay_ms': 250.0, 'floor_db': -18.0, 'n_fft': 2048, 'hop_length': 512, 'mix': 1.0}, 'param_ranges': {'amount': (0.0, 1.0), 'decay_ms': (20.0, 2000.0), 'floor_db': (-48.0, 0.0), 'n_fft': (256.0, 16384.0), 'hop_length': (32.0, 8192.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'decay': 'decay_ms', 'floor': 'floor_db'}, 'category': 'restoration', 'tags': ('restoration', 'de-reverb', 'room', 'tail'), 'description': 'STFT late-reverberation suppressor attenuating room decay tails while preserving direct onsets.', 'has_internal_mix': True},
    {'name': 'de_plosive', 'defaults': {'cutoff_hz': 120.0, 'threshold_db': -18.0, 'max_cut_db': 12.0, 'attack_ms': 2.0, 'release_ms': 60.0, 'mix': 1.0}, 'param_ranges': {'cutoff_hz': (40.0, 400.0), 'threshold_db': (-60.0, 0.0), 'max_cut_db': (0.0, 30.0), 'attack_ms': (0.2, 50.0), 'release_ms': (5.0, 500.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz', 'threshold': 'threshold_db', 'max_cut': 'max_cut_db', 'attack': 'attack_ms', 'release': 'release_ms'}, 'category': 'restoration', 'tags': ('restoration', 'de-plosive', 'vocal', 'pop'), 'description': 'Dynamic low-band plosive tamer attenuating P/B vocal pops while preserving vocal body.', 'has_internal_mix': True},
    {'name': 'cabinet_ir', 'defaults': {'preset': '4x12_vintage', 'ir_path': None, 'mix': 1.0, 'output_db': 0.0}, 'param_ranges': {'mix': (0.0, 1.0), 'output_db': (-24.0, 24.0)}, 'category': 'amp-cab', 'tags': ('cabinet', 'ir', 'guitar', 'amp'), 'presets': ('1x12_open', '2x12_combo', '4x12_vintage', '8x10_bass'), 'description': 'Minimum-phase speaker cabinet IR convolution with built-in presets or custom WAV IR.', 'has_internal_mix': True},
    {'name': 'channel_utility', 'defaults': {'dc_block': False, 'swap_lr': False, 'mono': False, 'invert_left': False, 'invert_right': False, 'gain_db': 0.0}, 'param_ranges': {'gain_db': (-60.0, 36.0)}, 'category': 'utility', 'tags': ('utility', 'gain', 'phase', 'mono'), 'description': 'Channel utility: 10 Hz DC blocker, L/R swap, phase invert, mono sum, and trim gain.'},
    {'name': 'clipper', 'defaults': {'ceiling_db': -1.0, 'drive_db': 0.0, 'oversample': 2, 'mix': 1.0}, 'param_ranges': {'ceiling_db': (-24.0, 0.0), 'drive_db': (-12.0, 36.0), 'oversample': (1.0, 4.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'ceiling': 'ceiling_db', 'drive': 'drive_db'}, 'category': 'dynamics', 'tags': ('clipper', 'saturation', 'limiter'), 'description': 'Oversampled tanh soft clipper backed by :func:`vibewhl.fx.effects.soft_clipper`.', 'has_internal_mix': True},
    {'name': 'formant_shift', 'defaults': {'semitones': 0.0, 'n_fft': 2048, 'hop_length': 512, 'cepstral_order': 100, 'mix': 1.0}, 'param_ranges': {'semitones': (-12.0, 12.0), 'n_fft': (256.0, 8192.0), 'hop_length': (64.0, 4096.0), 'cepstral_order': (8.0, 256.0), 'mix': (0.0, 1.0)}, 'category': 'vocal', 'tags': ('vocal', 'formant', 'pitch'), 'description': 'Cepstral spectral-envelope formant shifter preserving fundamental pitch.', 'has_internal_mix': True},
    {'name': 'guitar_amp', 'defaults': {'model': 'british_crunch', 'gain': 0.5, 'bass': 0.5, 'mid': 0.5, 'treble': 0.5, 'presence': 0.5, 'sag': 0.25, 'output_db': 0.0, 'mix': 1.0, 'oversample': 4}, 'param_ranges': {'gain': (0.0, 1.0), 'bass': (0.0, 1.0), 'mid': (0.0, 1.0), 'treble': (0.0, 1.0), 'presence': (0.0, 1.0), 'sag': (0.0, 1.0), 'output_db': (-24.0, 24.0), 'mix': (0.0, 1.0), 'oversample': (1.0, 8.0)}, 'category': 'amp-cab', 'tags': ('guitar', 'amp', 'distortion', 'tube'), 'presets': ('bass_tube', 'british_crunch', 'clean_twin', 'modern_high_gain'), 'description': 'Standalone guitar/bass tube amp with 4x oversampled waveshaping and 3-band tone stack.', 'has_internal_mix': True},
    {'name': 'haas_delay', 'defaults': {'delay_ms': 12.0, 'channel': 'right', 'mix': 1.0}, 'param_ranges': {'delay_ms': (0.1, 40.0), 'mix': (0.0, 1.0)}, 'category': 'stereo', 'tags': ('stereo', 'haas', 'delay', 'width'), 'description': 'Haas stereo widening delay (0.1..40.0 ms) with fractional-sample interpolation.', 'has_internal_mix': True},
    {'name': 'limiter', 'defaults': {'ceiling_db': -1.0, 'release_ms': 100.0, 'lookahead_ms': 5.0, 'true_peak': True}, 'param_ranges': {'ceiling_db': (-24.0, 0.0), 'release_ms': (5.0, 2000.0), 'lookahead_ms': (0.0, 20.0)}, 'param_aliases': {'ceiling': 'ceiling_db', 'release': 'release_ms'}, 'category': 'dynamics', 'tags': ('limiter', 'mastering', 'dynamics'), 'description': 'Pedalboard BrickwallLimiter enforcing a peak or true-peak ceiling.'},
    {'name': 'mid_side_eq', 'defaults': {'mid_hp_hz': None, 'mid_low_hz': 120.0, 'mid_low_db': 0.0, 'mid_peak_hz': 1000.0, 'mid_peak_db': 0.0, 'mid_peak_q': 1.0, 'mid_high_hz': 8000.0, 'mid_high_db': 0.0, 'side_hp_hz': None, 'side_low_hz': 120.0, 'side_low_db': 0.0, 'side_peak_hz': 2500.0, 'side_peak_db': 0.0, 'side_peak_q': 1.0, 'side_high_hz': 8000.0, 'side_high_db': 0.0}, 'param_ranges': {'mid_hp_hz': (20.0, 2000.0), 'mid_low_hz': (20.0, 2000.0), 'mid_low_db': (-24.0, 24.0), 'mid_peak_hz': (20.0, 20000.0), 'mid_peak_db': (-24.0, 24.0), 'mid_peak_q': (0.1, 20.0), 'mid_high_hz': (1000.0, 20000.0), 'mid_high_db': (-24.0, 24.0), 'side_hp_hz': (20.0, 2000.0), 'side_low_hz': (20.0, 2000.0), 'side_low_db': (-24.0, 24.0), 'side_peak_hz': (20.0, 20000.0), 'side_peak_db': (-24.0, 24.0), 'side_peak_q': (0.1, 20.0), 'side_high_hz': (1000.0, 20000.0), 'side_high_db': (-24.0, 24.0)}, 'category': 'eq', 'tags': ('eq', 'mid-side', 'stereo', 'mastering'), 'description': 'Independent Mid/Side EQ with high-pass, low-shelf, peak, and high-shelf filters.'},
    {'name': 'multiband_comp', 'defaults': {'ratio_lo': 2.0, 'ratio_mid': 2.2, 'ratio_hi': 2.5, 'thresh_lo': 0.22, 'thresh_mid': 0.18, 'thresh_hi': 0.12, 'low_hz': 200.0, 'high_hz': 4000.0}, 'param_ranges': {'ratio_lo': (1.0, 20.0), 'ratio_mid': (1.0, 20.0), 'ratio_hi': (1.0, 20.0), 'thresh_lo': (0.01, 1.0), 'thresh_mid': (0.01, 1.0), 'thresh_hi': (0.01, 1.0), 'low_hz': (30.0, 2000.0), 'high_hz': (500.0, 18000.0)}, 'category': 'dynamics', 'tags': ('compressor', 'multiband', 'mastering'), 'description': '3-band LR4 mastering multiband compressor.'},
    {'name': 'multiband_compressor', 'defaults': {'crossover_hz': (200.0, 4000.0), 'bands': None, 'threshold_db': -18.0, 'ratio': 2.0, 'attack_ms': 10.0, 'release_ms': 100.0, 'makeup_db': 0.0, 'bypass': False, 'mix': 1.0}, 'param_ranges': {'threshold_db': (-60.0, 0.0), 'ratio': (1.0, 20.0), 'attack_ms': (0.1, 200.0), 'release_ms': (5.0, 2000.0), 'makeup_db': (-12.0, 24.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'threshold': 'threshold_db', 'attack': 'attack_ms', 'release': 'release_ms'}, 'category': 'dynamics', 'tags': ('compressor', 'multiband', 'dynamics'), 'description': 'Parametric 2-to-4-band LR4 multiband compressor with per-band controls.', 'has_internal_mix': True},
    {'name': 'multiband_imager', 'defaults': {'crossovers': (140.0, 3500.0), 'widths': (0.0, 1.0, 1.25), 'linear_phase': False}, 'param_ranges': {'crossovers': (20.0, 20000.0), 'widths': (0.0, 2.5)}, 'category': 'stereo', 'tags': ('stereo', 'imager', 'multiband', 'width'), 'description': 'Multiband stereo imager applying per-band width across configurable crossovers.'},
    {'name': 'noise_gate', 'defaults': {'threshold_db': -40.0, 'ratio': 10.0, 'attack_ms': 1.0, 'release_ms': 100.0}, 'param_ranges': {'threshold_db': (-80.0, 0.0), 'ratio': (1.0, 100.0), 'attack_ms': (0.1, 200.0), 'release_ms': (5.0, 2000.0)}, 'param_aliases': {'threshold': 'threshold_db', 'attack': 'attack_ms', 'release': 'release_ms'}, 'category': 'dynamics', 'tags': ('gate', 'noise-gate', 'dynamics'), 'description': 'Pedalboard NoiseGate attenuating signal segments below ``threshold_db``.'},
    {'name': 'pitch_correct', 'defaults': {'key': 'C', 'scale': 'major', 'retune_speed': 0.8, 'humanize': 0.0, 'fmin': 65.0, 'fmax': 1000.0, 'mix': 1.0}, 'param_ranges': {'retune_speed': (0.0, 1.0), 'humanize': (0.0, 1.0), 'fmin': (30.0, 2000.0), 'fmax': (100.0, 19200.0), 'mix': (0.0, 1.0)}, 'category': 'vocal', 'tags': ('vocal', 'pitch', 'autotune'), 'description': 'Scale-quantized vocal pitch correction using `librosa.pyin` F0 tracking.', 'has_internal_mix': True},
    {'name': 'rotary_speaker', 'defaults': {'speed': 'fast', 'horn_rate_hz': None, 'drum_rate_hz': None, 'crossover_hz': 800.0, 'doppler_depth': 0.5, 'am_depth': 0.45, 'stereo_width': 0.85, 'mix': 1.0}, 'param_ranges': {'speed': (0.05, 20.0), 'horn_rate_hz': (0.05, 20.0), 'drum_rate_hz': (0.05, 20.0), 'crossover_hz': (150.0, 4000.0), 'doppler_depth': (0.0, 1.0), 'am_depth': (0.0, 1.0), 'stereo_width': (0.0, 1.0), 'mix': (0.0, 1.0)}, 'category': 'modulation', 'tags': ('modulation', 'rotary', 'leslie', 'organ'), 'description': 'Split-band Leslie-style rotary speaker with horn/drum Doppler and AM stereo panning.', 'has_internal_mix': True},
    {'name': 'soft_clipper', 'defaults': {'ceiling_db': -0.9, 'oversample': 4, 'drive_db': 0.0}, 'param_ranges': {'ceiling_db': (-24.0, 0.0), 'oversample': (1.0, 4.0), 'drive_db': (-12.0, 36.0)}, 'param_aliases': {'ceiling': 'ceiling_db', 'drive': 'drive_db'}, 'category': 'distortion', 'tags': ('clipper', 'saturation', 'mastering'), 'description': 'Oversampled tanh soft-clipper to tame transients without aliasing.'},
    {'name': 'tape_delay', 'defaults': {'delay_seconds': 0.35, 'feedback': 0.45, 'wow': 0.25, 'flutter': 0.15, 'saturation': 0.35, 'lp_hz': 4800.0, 'hp_hz': 160.0, 'mix': 0.35}, 'param_ranges': {'delay_seconds': (0.01, 2.5), 'feedback': (0.0, 0.98), 'wow': (0.0, 1.0), 'flutter': (0.0, 1.0), 'saturation': (0.0, 1.0), 'lp_hz': (300.0, 21600.0), 'hp_hz': (20.0, 4000.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'fb': 'feedback', 'time': 'delay_seconds'}, 'category': 'delay', 'tags': ('delay', 'tape', 'echo', 'vintage'), 'description': 'Analog tape delay with wow/flutter LFOs, feedback saturation, and LP/HP damping.', 'has_internal_mix': True},
    {'name': 'tape_warmth', 'defaults': {'warmth': 0.0, 'oversample': 4}, 'param_ranges': {'warmth': (0.0, 1.0), 'oversample': (1.0, 4.0)}, 'category': 'distortion', 'tags': ('tape', 'saturation', 'warmth', 'mastering'), 'description': 'Gentle even-harmonic warm tape saturation with HF roll-off and DC blocker.'},
    {'name': 'ultrasonic_lowpass', 'defaults': {'cutoff_hz': 18500.0, 'order': 4}, 'param_ranges': {'cutoff_hz': (1000.0, 23520.0), 'order': (1.0, 8.0)}, 'param_aliases': {'cutoff': 'cutoff_hz', 'freq': 'cutoff_hz'}, 'category': 'filter', 'tags': ('filter', 'lowpass', 'mastering'), 'description': 'Butterworth ultrasonic lowpass filter to clean dense HF peaks before limiting.'},
    {'name': 'vibrato', 'defaults': {'rate_hz': 5.5, 'depth_cents': 25.0, 'stereo_phase_deg': 0.0, 'mix': 1.0}, 'param_ranges': {'rate_hz': (0.05, 25.0), 'depth_cents': (0.0, 200.0), 'stereo_phase_deg': (0.0, 360.0), 'mix': (0.0, 1.0)}, 'param_aliases': {'rate': 'rate_hz'}, 'category': 'modulation', 'tags': ('modulation', 'vibrato', 'pitch'), 'description': 'LFO fractional-delay pitch vibrato.', 'has_internal_mix': True},
    {'name': 'vocoder', 'defaults': {'carrier': 'saw', 'bands': 24, 'low_hz': 80.0, 'high_hz': 8000.0, 'attack_ms': 5.0, 'release_ms': 30.0, 'formant_shift_bands': 0.0, 'carrier_freq_hz': 110.0, 'mix': 1.0}, 'param_ranges': {'bands': (4.0, 64.0), 'low_hz': (40.0, 9600.0), 'high_hz': (80.0, 21600.0), 'attack_ms': (0.2, 200.0), 'release_ms': (1.0, 1000.0), 'formant_shift_bands': (-12.0, 12.0), 'carrier_freq_hz': (40.0, 2000.0), 'mix': (0.0, 1.0)}, 'category': 'vocal', 'tags': ('vocal', 'vocoder', 'synth'), 'description': '16-to-32-band Butterworth channel vocoder with external or internal carrier.', 'has_internal_mix': True},
)


_AUTO_STREAM_SAFE_STAGES: frozenset[str] = frozenset({"limiter", "noise_gate"})


def _register_builtin_stages() -> None:
    for spec in _BUILTIN_STAGE_SPECS:
        name = str(spec["name"])
        register_fx_stage(
            FXStageDescriptor(
                name=name,
                factory=_make_stage_factory(name),
                defaults=dict(spec.get("defaults", {})),
                param_ranges=dict(spec.get("param_ranges", {})),
                param_aliases=dict(spec.get("param_aliases", {})),
                category=str(spec.get("category", "utility")),
                tags=tuple(spec.get("tags", ())),
                description=str(spec.get("description", "")),
                presets=tuple(spec.get("presets", ())),
                has_internal_mix=bool(spec.get("has_internal_mix", False)),
                supports_sidechain_context=bool(spec.get("supports_sidechain_context", False)),
                sidechain_param=spec.get("sidechain_param"),
                stream_safe=bool(spec.get("stream_safe", False)),
            )
        )
    # Auto-register any additional FXChain stage methods (e.g. amp/cab, vocal DSP,
    # tape_warmth, multiband_imager, etc.) so FX_STAGE_REGISTRY is 100% complete.
    for name in sorted(_ORIGINAL_METHODS):
        if name in FX_STAGE_REGISTRY:
            continue
        orig = _ORIGINAL_METHODS[name]
        sig = inspect.signature(orig)
        defaults: dict[str, Any] = {}
        has_mix = False
        for pname, param in sig.parameters.items():
            if pname == "self":
                continue
            if pname == "mix":
                has_mix = True
            if param.default is not inspect.Parameter.empty:
                defaults[pname] = param.default
        doc_lines = (inspect.getdoc(orig) or "").splitlines()
        desc_text = doc_lines[0].strip() if doc_lines else f"FXChain.{name} stage."
        aliases = dict(_PARAM_ALIASES.get(name, {}))
        register_fx_stage(
            FXStageDescriptor(
                name=name,
                factory=_make_stage_factory(name),
                defaults=defaults,
                param_aliases=aliases,
                category="utility",
                tags=(name,),
                description=desc_text,
                has_internal_mix=has_mix,
                stream_safe=name in _AUTO_STREAM_SAFE_STAGES,
            )
        )


_register_builtin_stages()

# Read-only allowlist of public fluent FX stage method names safe for preset dispatch.
ALLOWED_PRESET_STAGES: frozenset[str] = frozenset(FX_STAGE_REGISTRY)
SUPPORTED_FX_STAGES: frozenset[str] = ALLOWED_PRESET_STAGES
