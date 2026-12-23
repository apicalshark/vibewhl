"""ParallelFX wrapper and plugin parameter metadata tables for FXChain."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.validation import ValidationIssue
from vibewhl.fx import modular as _modular

if TYPE_CHECKING:
    from vibewhl.fx.chain import FXChain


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
            issues.extend(
                _modular._validate_branch_issues(branch, f"{location}.chains[{idx}]")
            )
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
        for idx, (branch, weight) in enumerate(
            zip(self.chains, self.weights, strict=True)
        ):
            if branch is None:
                branch_out = buf.data
            elif hasattr(branch, "process") and callable(branch.process):
                branch_out = (
                    branch.process(AudioBuffer(buf.data.copy())).pad_or_trim(n).data
                )
            elif callable(branch):
                raw_branch_out = branch(AudioBuffer(buf.data.copy()))
                if not isinstance(raw_branch_out, AudioBuffer):
                    raw_branch_out = AudioBuffer.from_array(np.asarray(raw_branch_out))
                branch_out = raw_branch_out.pad_or_trim(n).data
            else:
                raise TypeError(
                    f"ParallelFX branch {type(branch).__name__} is not processible"
                )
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
                    **_modular._serialize_fx_branch(branch),
                }
                for idx, (branch, w) in enumerate(
                    zip(self.chains, self.weights, strict=True)
                )
            ],
        }

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)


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
