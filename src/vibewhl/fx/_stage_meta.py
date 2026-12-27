"""ParallelFX wrapper and plugin parameter metadata tables for FXChain."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.validation import ValidationIssue
from vibewhl.fx import modular as _modular

if TYPE_CHECKING:
    from vibewhl.core.timeline import Timeline
    from vibewhl.fx.chain import FXChain


class ParallelFX:
    """Parallel multi-chain FX container (Patcher-lite) with linear branch weights.

    Each branch receives the same input buffer; outputs are summed with
    ``weights`` (default equal weights ``1/n``).  An empty branch is dry.
    """

    _accepts_fx_context: bool = True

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

    def uses_dawdreamer(self, _seen: set[int] | None = None) -> bool:
        """Return True if any parallel branch invokes DawDreamer/Faust."""
        from vibewhl.core.faust_util import object_uses_dawdreamer

        seen = set() if _seen is None else _seen
        seen.add(id(self))
        return any(object_uses_dawdreamer(ch, seen) for ch in self.chains)

    def freeze_payload(self) -> dict[str, Any]:
        """Return deterministic state for track freeze fingerprinting."""
        return {
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "chains": list(self.chains),
            "weights": [float(w) for w in self.weights],
            "enabled": bool(self.enabled),
            "mix": float(self.mix),
        }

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
            issues.extend(
                _modular._validate_branch_issues(branch, f"{location}.chains[{idx}]")
            )
        return issues

    @property
    def latency_samples(self) -> int:
        """Maximum reported branch latency in samples (>= 0) across active branches."""
        if not self.enabled:
            return 0
        from vibewhl.fx import modular as _modular

        max_lat = 0
        for branch, weight in zip(self.chains, self.weights, strict=True):
            if float(weight) == 0.0 or branch is None:
                continue
            max_lat = max(max_lat, _modular._estimate_branch_latency_samples(branch))
        return max_lat

    def process(
        self,
        buf: AudioBuffer,
        *,
        weight_curves: Mapping[int, np.ndarray] | None = None,
        timeline: Timeline | None = None,
        sidechain_trigger: AudioBuffer | None = None,
        sidechain_resolver: Callable[[str], AudioBuffer | None] | None = None,
    ) -> AudioBuffer:
        if buf.num_samples == 0:
            return AudioBuffer.silence(0)
        if not self.enabled or self.mix <= 0.0:
            return AudioBuffer(buf.data.copy())
        from vibewhl.fx import modular as _modular

        n = buf.num_samples
        rendered: list[tuple[int, float, np.ndarray, int]] = []
        for idx, (branch, weight) in enumerate(
            zip(self.chains, self.weights, strict=True)
        ):
            if branch is None:
                branch_out = np.asarray(buf.data, dtype=np.float64)
                lat = 0
            else:
                if hasattr(branch, "process") and callable(branch.process):
                    if getattr(branch, "_accepts_fx_context", False) or hasattr(
                        branch, "_stages"
                    ):
                        branch_out = np.asarray(
                            branch.process(
                                AudioBuffer(buf.data.copy()),
                                timeline=timeline,
                                sidechain_trigger=sidechain_trigger,
                                sidechain_resolver=sidechain_resolver,
                            ).data,
                            dtype=np.float64,
                        )
                    else:
                        branch_out = np.asarray(
                            branch.process(AudioBuffer(buf.data.copy())).data,
                            dtype=np.float64,
                        )
                elif callable(branch):
                    raw_branch_out = branch(AudioBuffer(buf.data.copy()))
                    if not isinstance(raw_branch_out, AudioBuffer):
                        raw_branch_out = AudioBuffer.from_array(
                            np.asarray(raw_branch_out)
                        )
                    branch_out = np.asarray(raw_branch_out.data, dtype=np.float64)
                else:
                    raise TypeError(
                        f"ParallelFX branch {type(branch).__name__} is not processible"
                    )
                lat = _modular._estimate_branch_latency_samples(branch)
            rendered.append((idx, float(weight), branch_out, lat))

        aligned_branches, out_len, max_lat = _modular._align_latency_branches(
            [(arr, lat) for _, _, arr, lat in rendered], n
        )
        out = np.zeros((2, out_len), dtype=np.float64)
        for (idx, weight, _, _), aligned_arr in zip(
            rendered, aligned_branches, strict=True
        ):
            m = aligned_arr.shape[1]
            if weight_curves is not None and idx in weight_curves:
                w_arr = np.asarray(weight_curves[idx], dtype=np.float64).reshape(-1)
                if w_arr.size == 0:
                    w_arr = np.full(m, weight, dtype=np.float64)
                elif w_arr.size < m:
                    w_arr = np.pad(w_arr, (0, m - w_arr.size), mode="edge")
                else:
                    w_arr = w_arr[:m]
                out[:, :m] += w_arr[np.newaxis, :] * aligned_arr
            else:
                out[:, :m] += weight * aligned_arr
        if self.mix < 1.0:
            aligned_dry = _modular._delay_leading_samples(
                buf.data.astype(np.float64), max_lat, out_len
            )
            out = (1.0 - self.mix) * aligned_dry + self.mix * out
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
                    **_modular._serialize_fx_branch(branch),
                }
                for idx, (branch, w) in enumerate(
                    zip(self.chains, self.weights, strict=True)
                )
            ],
        }

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)

    def clone(self) -> ParallelFX:
        """Return an independent deep copy of this ParallelFX rack."""
        return copy.deepcopy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> ParallelFX:
        cloned = ParallelFX(
            [copy.deepcopy(branch, memo) for branch in self.chains],
            list(self.weights),
            enabled=self.enabled,
            mix=self.mix,
        )
        memo[id(self)] = cloned
        return cloned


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
    ("sine_retuner", "target_midi"): 69.0,
    ("SineRetuner", "target_midi"): 69.0,
}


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
    "track_utility": {"gain": "gain_db"},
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
    "optical_leveler": {
        "threshold": "threshold_db",
        "attack": "attack_ms",
        "release": "release_ms",
    },
    "multiband_saturator": {"drive": "drive_db", "mode": "style"},
    "eq_highpass": {
        "cutoff": "cutoff_frequency_hz",
        "cutoff_hz": "cutoff_frequency_hz",
        "freq": "cutoff_frequency_hz",
    },
    "eq_low_shelf": {
        "cutoff": "cutoff_frequency_hz",
        "cutoff_hz": "cutoff_frequency_hz",
        "freq": "cutoff_frequency_hz",
        "gain": "gain_db",
    },
    "eq_mud_peak": {
        "cutoff": "cutoff_frequency_hz",
        "cutoff_hz": "cutoff_frequency_hz",
        "freq": "cutoff_frequency_hz",
        "gain": "gain_db",
    },
    "eq_mid_peak": {
        "cutoff": "cutoff_frequency_hz",
        "cutoff_hz": "cutoff_frequency_hz",
        "freq": "cutoff_frequency_hz",
        "gain": "gain_db",
    },
    "eq_deharsh_peak": {
        "cutoff": "cutoff_frequency_hz",
        "cutoff_hz": "cutoff_frequency_hz",
        "freq": "cutoff_frequency_hz",
        "gain": "gain_db",
    },
    "eq_presence_peak": {
        "cutoff": "cutoff_frequency_hz",
        "cutoff_hz": "cutoff_frequency_hz",
        "freq": "cutoff_frequency_hz",
        "gain": "gain_db",
    },
    "eq_air_shelf": {
        "cutoff": "cutoff_frequency_hz",
        "cutoff_hz": "cutoff_frequency_hz",
        "freq": "cutoff_frequency_hz",
        "gain": "gain_db",
    },
    "glue_compressor": {
        "threshold": "threshold_db",
        "attack": "attack_ms",
        "release": "release_ms",
    },
    "ultrasonic_lowpass": {
        "cutoff": "cutoff_hz",
        "freq": "cutoff_hz",
        "frequency": "cutoff_hz",
    },
    "soft_clipper": {"ceiling": "ceiling_db", "drive": "drive_db"},
    "stereo_width": {"stereo_width": "width"},
    "tape_warmth": {"tape_warmth": "warmth", "drive": "warmth"},
}


def clone_stage_processor_helper(
    stage: Any,
    params: dict[str, Any],
    overrides: dict[str, float] | None,
    memo: dict[int, Any] | None,
    original_methods: dict[str, Any],
    build_method_fn: Any,
    rebuild_plugin_fn: Any,
) -> Any:
    """Build a fresh, state-isolated processor for ``FXStage.fresh_stage`` / ``__deepcopy__``."""
    if isinstance(stage.processor, ParallelFX):
        cloned_chains = [
            copy.deepcopy(branch, memo) if memo is not None else copy.deepcopy(branch)
            for branch in stage.processor.chains
        ]
        new_weights = list(stage.processor.weights)
        for raw_key, val in (overrides or {}).items():
            key = stage.param_name(raw_key)
            w_idx = stage._parse_parallel_weight_index(key)
            if w_idx is not None:
                if not (0 <= w_idx < len(new_weights)):
                    raise KeyError(
                        f"ParallelFX stage '{stage.name}' weight index {w_idx} out of range"
                    )
                new_weights[w_idx] = float(val)
        return ParallelFX(
            cloned_chains,
            new_weights,
            enabled=stage.processor.enabled,
            mix=stage.processor.mix,
        )
    if getattr(stage.processor, "_is_fx_container_stage", False):
        if overrides and hasattr(stage.processor, "with_overrides"):
            return stage.processor.with_overrides(overrides)
        if memo is not None:
            return copy.deepcopy(stage.processor, memo)
        if hasattr(stage.processor, "clone") and callable(stage.processor.clone):
            return stage.processor.clone()
        return copy.deepcopy(stage.processor)
    if overrides:
        return stage.make_processor(overrides)
    from vibewhl.fx._studio_registry import is_registered_studio_fx

    if stage.method_name is not None and (
        stage.method_name in original_methods
        or is_registered_studio_fx(stage.method_name)
    ):
        return build_method_fn(stage.method_name, dict(params))[0]
    if stage.is_plugin:
        return rebuild_plugin_fn(stage.processor, stage.plugin_config, {})
    if hasattr(stage.processor, "clone") and callable(stage.processor.clone):
        return stage.processor.clone()
    try:
        return (
            copy.deepcopy(stage.processor, memo)
            if memo is not None
            else copy.deepcopy(stage.processor)
        )
    except (TypeError, AttributeError):
        return stage.processor


def deepcopy_fx_stage_helper(
    stage: Any,
    memo: dict[int, Any],
    capture_plugin_config_fn: Any,
) -> Any:
    """Deep-copy an FXStage while preserving memo registration and isolating DSP state."""
    cls: Any = type(stage)
    cloned = cls.__new__(cls)
    memo[id(stage)] = cloned
    params = copy.deepcopy(stage.params, memo)
    processor = stage._clone_processor(params, overrides=None, memo=memo)
    plugin_cfg = (
        capture_plugin_config_fn(processor)
        if stage.is_plugin
        else copy.deepcopy(stage.plugin_config, memo)
    )
    cloned.processor = processor
    cloned.is_plugin = bool(stage.is_plugin)
    cloned.name = str(stage.name)
    cloned.enabled = bool(stage.enabled)
    cloned.mix = float(stage.mix)
    cloned.method_name = stage.method_name
    cloned.params = params
    cloned.plugin_config = plugin_cfg
    cloned.stream_safe = bool(stage.stream_safe)
    cloned.requires_main_thread = bool(getattr(stage, "requires_main_thread", False))
    cloned.explicit_params = set(getattr(stage, "explicit_params", ()))
    cloned._latency_samples = getattr(stage, "_latency_samples", None)
    return cloned


def fresh_stage_helper(
    stage: Any,
    overrides: dict[str, float] | None,
    capture_plugin_config_fn: Any,
) -> Any:
    """Build a fresh FXStage with optional parameter overrides and isolated DSP state."""
    params = copy.deepcopy(stage.params)
    next_enabled = stage.enabled
    next_mix = stage.mix
    if isinstance(params.get("weights"), list):
        params["weights"] = list(params["weights"])
    for raw_key, value in (overrides or {}).items():
        key = stage.param_name(raw_key)
        if key == "enabled":
            next_enabled = bool(float(value) >= 0.5)
            continue
        if stage._is_stage_mix_param(key):
            next_mix = float(np.clip(float(value), 0.0, 1.0))
            continue
        w_idx = stage._parse_parallel_weight_index(key)
        if w_idx is not None:
            assert isinstance(stage.processor, ParallelFX)
            if not (0 <= w_idx < len(stage.processor.weights)):
                raise KeyError(
                    f"ParallelFX stage '{stage.name}' weight index {w_idx} out of range"
                )
            if isinstance(params.get("weights"), list) and w_idx < len(
                params["weights"]
            ):
                params["weights"][w_idx] = float(value)
            continue
        if key not in params:
            raise KeyError(f"FX stage '{stage.name}' has no parameter '{raw_key}'.")
        if (
            isinstance(params[key], int)
            and not isinstance(params[key], bool)
            and not (str(raw_key) == "sample_rate" and key == "sample_rate_div")
        ):
            params[key] = round(float(value))
        else:
            params[key] = stage._resolve_value(str(raw_key), key, float(value))
    processor = stage._clone_processor(params, overrides=overrides)
    plugin_cfg = (
        capture_plugin_config_fn(processor)
        if stage.is_plugin
        else copy.deepcopy(stage.plugin_config)
    )
    return type(stage)(
        processor=processor,
        is_plugin=stage.is_plugin,
        name=stage.name,
        enabled=next_enabled,
        mix=next_mix,
        method_name=stage.method_name,
        params=params,
        plugin_config=plugin_cfg,
        stream_safe=stage.stream_safe,
        requires_main_thread=bool(getattr(stage, "requires_main_thread", False)),
        explicit_params=set(getattr(stage, "explicit_params", ())),
        _latency_samples=getattr(stage, "_latency_samples", None),
    )
