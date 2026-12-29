"""Aquanode Modular Patch Engine and deterministic Control/LFO/EG/CV blocks.

Provides:
- :class:`AquanodeModularPatch`: directed audio/CV/MIDI node-and-cable graph with
  automatic topological scheduling, 1-block feedback-loop handling with DC-blocking
  and soft-limiting, and deterministic ``mutate()`` / ``breed()`` patch genetics.
- 11 pure-NumPy deterministic modulation & CV processors:
  :class:`SkewLFO`, :class:`DrawLFO`, :class:`RandomSweep`, :class:`DXEnvelope`,
  :class:`DXPitchEG`, :class:`AnalogEG`, :class:`CurveCV`, :class:`SlewLimiter`,
  :class:`PitchQuantizer`, :class:`SampleAndHold`, :class:`StateMorph`.
"""

from __future__ import annotations

import contextvars
import copy
import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)
from vibewhl.core.timeline import NoteEvent

SignalKind = Literal["audio", "cv", "midi"]
_VALID_SIGNAL_KINDS: tuple[str, ...] = ("audio", "cv", "midi")

_SCALE_INTERVALS: dict[str, tuple[int, ...]] = {
    "chromatic": tuple(range(12)),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "pentatonic_major": (0, 2, 4, 7, 9),
    "pentatonic_minor": (0, 3, 5, 7, 10),
    "blues": (0, 3, 5, 6, 7, 10),
    "whole_tone": (0, 2, 4, 6, 8, 10),
}


def _validate_sample_rate(sample_rate: int, *, owner: str = "CV block") -> int:
    """Enforce VibeWHL's fixed 48 kHz internal clock invariant."""
    sr = int(sample_rate)
    if sr != SAMPLE_RATE:
        raise ParameterValidationError(
            f"{owner} requires sample_rate={SAMPLE_RATE}, got {sample_rate!r}. "
            "VibeWHL uses a fixed 48 kHz internal clock; resample external I/O at the boundary."
        )
    return sr


def _eval_optional_source(
    source: Any,
    timeline: Any,
    num_samples: int,
    kwargs: Mapping[str, Any],
) -> np.ndarray | None:
    """Resolve an optional CV/modulator input to a 1D float32 array of length ``num_samples``."""
    raw = kwargs.get("cv", kwargs.get("source", source))
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        arr = np.asarray(raw, dtype=np.float32).reshape(-1)
        if arr.size < num_samples:
            arr = np.pad(arr, (0, num_samples - arr.size), mode="edge")
        return arr[:num_samples]
    if isinstance(raw, (int, float, np.integer, np.floating)):
        return np.full(num_samples, float(raw), dtype=np.float32)
    if hasattr(raw, "evaluate") and callable(raw.evaluate):
        out = raw.evaluate(timeline, num_samples)
        arr = np.asarray(out, dtype=np.float32).reshape(-1)
        if arr.size < num_samples:
            arr = np.pad(arr, (0, num_samples - arr.size), mode="edge")
        return arr[:num_samples]
    raise ParameterValidationError(
        f"Unsupported CV source type '{type(raw).__name__}'."
    )


def _serialize_nested_mod(mod: Any) -> dict[str, Any]:
    """Serialize a nested modulator via its ``to_dict()`` method."""
    if hasattr(mod, "to_dict") and callable(mod.to_dict):
        return dict(mod.to_dict())
    raise ParameterValidationError(
        f"Nested modulator of type '{type(mod).__name__}' does not implement to_dict()."
    )


def _deserialize_local_cv(
    data: Mapping[str, Any],
    deserializer: Callable[[Mapping[str, Any]], Any] | None = None,
) -> Any:
    """Deserialize a nested CV block locally or via an injected modulator deserializer."""
    if deserializer is not None:
        return deserializer(data)
    mtype = str(data.get("type", "")).strip()
    local_map: dict[str, type[Any]] = {
        "SkewLFO": SkewLFO,
        "DrawLFO": DrawLFO,
        "RandomSweep": RandomSweep,
        "DXEnvelope": DXEnvelope,
        "DXPitchEG": DXPitchEG,
        "AnalogEG": AnalogEG,
        "CurveCV": CurveCV,
        "SlewLimiter": SlewLimiter,
        "PitchQuantizer": PitchQuantizer,
        "SampleAndHold": SampleAndHold,
        "StateMorph": StateMorph,
        "StateMorphModulator": StateMorphModulator,
        "AquanodeModularPatchModulator": AquanodeModularPatchModulator,
    }
    cls = local_map.get(mtype)
    if cls is None:
        raise ParameterValidationError(
            f"Unknown CV block type '{mtype}'; deserialize via vibewhl.core.modulation.deserialize_modulator()."
        )
    return cls.from_dict(data)


# ------------------------------------------------------------------ Control / LFO / EG / CV Blocks


class _CVBlockBase:
    """Shared evaluation, zero-length guard, and serialization helpers for Aquanode CV blocks."""

    @staticmethod
    def _normalize_num_samples(num_samples: int) -> int:
        return max(0, int(num_samples))

    @staticmethod
    def _empty_cv() -> np.ndarray:
        return np.zeros(0, dtype=np.float32)

    @staticmethod
    def _resolve_gate_samples(kwargs: Mapping[str, Any]) -> int | None:
        gate_samples = kwargs.get("gate_samples")
        if gate_samples is None and kwargs.get("gate") is not None:
            gate_arr = np.asarray(kwargs["gate"], dtype=np.float32).reshape(-1)
            active = np.flatnonzero(gate_arr >= 0.5)
            if active.size > 0:
                gate_samples = int(active[-1]) + 1
        return gate_samples

    def _serialize_fields(self, **fields: Any) -> dict[str, Any]:
        return {"type": type(self).__name__, **fields}

    @staticmethod
    def _deserialize_optional_source(
        data: Mapping[str, Any],
        _deserialize: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> Any:
        raw_src = data.get("source")
        if raw_src is None:
            return None
        return _deserialize_local_cv(raw_src, _deserialize)


class _TimedCVGeneratorBase(_CVBlockBase):
    """Shared ModulationGraph adapter for time-indexed CV generators."""

    def generate(self, num_samples: int, *, start_sample: int = 0) -> np.ndarray:
        raise NotImplementedError

    def evaluate(self, timeline: Any, num_samples: int, **kwargs: Any) -> np.ndarray:
        """Evaluate as a :class:`~vibewhl.core.modulation.ModulationGraph` modulator."""
        del timeline
        return self.generate(
            num_samples, start_sample=int(kwargs.get("start_sample", 0))
        )


class _EnvelopeCVBase(_CVBlockBase):
    """Shared ModulationGraph adapter for gate-driven envelope generators."""

    def generate(
        self, num_samples: int, *, gate_samples: int | None = None
    ) -> np.ndarray:
        raise NotImplementedError

    def evaluate(self, timeline: Any, num_samples: int, **kwargs: Any) -> np.ndarray:
        """Evaluate as a :class:`~vibewhl.core.modulation.ModulationGraph` modulator."""
        del timeline
        return self.generate(
            num_samples, gate_samples=self._resolve_gate_samples(kwargs)
        )


class _SourceCVProcessorBase(_CVBlockBase):
    """Shared optional-source resolution and serialization for CV processors."""

    source: Any

    def _resolve_source_cv(
        self,
        timeline: Any,
        num_samples: int,
        kwargs: Mapping[str, Any],
        *,
        default_zero: bool = True,
    ) -> tuple[int, np.ndarray | None]:
        n = self._normalize_num_samples(num_samples)
        if n == 0:
            return 0, None
        cv = _eval_optional_source(self.source, timeline, n, kwargs)
        if cv is None and default_zero:
            cv = np.zeros(n, dtype=np.float32)
        return n, cv

    def _serialize_with_source(self, **fields: Any) -> dict[str, Any]:
        payload = self._serialize_fields(**fields)
        if self.source is not None:
            payload["source"] = _serialize_nested_mod(self.source)
        return payload


class SkewLFO(_TimedCVGeneratorBase):
    """Skewed-symmetry LFO supporting ``triangle``, ``sine``, ``saw``, and ``square`` shapes."""

    def __init__(
        self,
        *,
        rate_hz: float = 1.5,
        skew: float = 0.5,
        shape: Literal["triangle", "sine", "saw", "square"] = "triangle",
        phase: float = 0.0,
        depth: float = 1.0,
        bipolar: bool = True,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        if float(rate_hz) < 0.0:
            raise ParameterValidationError(
                f"SkewLFO rate_hz must be >= 0, got {rate_hz!r}"
            )
        sh = str(shape).strip().lower()
        if sh not in ("triangle", "sine", "saw", "square"):
            raise ParameterValidationError(
                f"SkewLFO shape must be triangle/sine/saw/square, got {shape!r}"
            )
        self.rate_hz: float = float(rate_hz)
        self.skew: float = float(np.clip(skew, 0.02, 0.98))
        self.shape: Literal["triangle", "sine", "saw", "square"] = sh  # type: ignore[assignment]
        self.phase: float = float(phase)
        self.depth: float = float(depth)
        self.bipolar: bool = bool(bipolar)
        self.sample_rate: int = _validate_sample_rate(sample_rate, owner="SkewLFO")

    def generate(self, num_samples: int, *, start_sample: int = 0) -> np.ndarray:
        """Evaluate ``num_samples`` of float32 CV."""
        n = self._normalize_num_samples(num_samples)
        if n == 0:
            return self._empty_cv()
        t = (np.arange(n, dtype=np.float64) + float(start_sample)) / float(
            self.sample_rate
        )
        frac = np.remainder(t * self.rate_hz + self.phase, 1.0)
        sk = self.skew
        warped = np.where(
            frac < sk,
            0.5 * (frac / sk),
            0.5 + 0.5 * ((frac - sk) / (1.0 - sk)),
        )
        if self.shape == "sine":
            sig = np.sin(2.0 * np.pi * warped)
        elif self.shape == "saw":
            sig = 2.0 * warped - 1.0
        elif self.shape == "square":
            sig = np.where(frac < sk, 1.0, -1.0)
        else:
            sig = 1.0 - 4.0 * np.abs(warped - 0.5)
        if not self.bipolar:
            sig = 0.5 * (sig + 1.0)
        return (sig * self.depth).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return self._serialize_fields(
            rate_hz=self.rate_hz,
            skew=self.skew,
            shape=self.shape,
            phase=self.phase,
            depth=self.depth,
            bipolar=self.bipolar,
            sample_rate=self.sample_rate,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SkewLFO:
        return cls(
            rate_hz=float(data.get("rate_hz", 1.5)),
            skew=float(data.get("skew", 0.5)),
            shape=data.get("shape", "triangle"),
            phase=float(data.get("phase", 0.0)),
            depth=float(data.get("depth", 1.0)),
            bipolar=bool(data.get("bipolar", True)),
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
        )


class DrawLFO(_TimedCVGeneratorBase):
    """User-drawn multi-point wavetable LFO with linear or cosine smoothing."""

    def __init__(
        self,
        points: Sequence[float] = (0.0, 1.0, 0.25, -0.8, 0.0),
        *,
        rate_hz: float = 1.0,
        phase: float = 0.0,
        depth: float = 1.0,
        bipolar: bool = True,
        smooth: bool = True,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        pts = np.asarray(points, dtype=np.float64).reshape(-1)
        if pts.size < 2:
            raise ParameterValidationError("DrawLFO requires at least 2 points.")
        self.points: np.ndarray = pts
        self.rate_hz: float = max(0.0, float(rate_hz))
        self.phase: float = float(phase)
        self.depth: float = float(depth)
        self.bipolar: bool = bool(bipolar)
        self.smooth: bool = bool(smooth)
        self.sample_rate: int = _validate_sample_rate(sample_rate, owner="DrawLFO")

    def generate(self, num_samples: int, *, start_sample: int = 0) -> np.ndarray:
        """Evaluate ``num_samples`` of float32 CV."""
        n = self._normalize_num_samples(num_samples)
        if n == 0:
            return self._empty_cv()
        t = (np.arange(n, dtype=np.float64) + float(start_sample)) / float(
            self.sample_rate
        )
        frac = np.remainder(t * self.rate_hz + self.phase, 1.0)
        m = self.points.size
        pos = frac * float(m - 1)
        idx0 = np.floor(pos).astype(np.int64)
        idx1 = np.minimum(idx0 + 1, m - 1)
        alpha = pos - idx0
        if self.smooth:
            alpha = 0.5 - 0.5 * np.cos(np.pi * alpha)
        sig = (1.0 - alpha) * self.points[idx0] + alpha * self.points[idx1]
        if not self.bipolar:
            sig = np.clip(0.5 * (sig + 1.0), 0.0, 1.0)
        return (sig * self.depth).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return self._serialize_fields(
            points=[float(v) for v in self.points],
            rate_hz=self.rate_hz,
            phase=self.phase,
            depth=self.depth,
            bipolar=self.bipolar,
            smooth=self.smooth,
            sample_rate=self.sample_rate,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DrawLFO:
        return cls(
            points=[float(v) for v in data.get("points", (0.0, 1.0, 0.25, -0.8, 0.0))],
            rate_hz=float(data.get("rate_hz", 1.0)),
            phase=float(data.get("phase", 0.0)),
            depth=float(data.get("depth", 1.0)),
            bipolar=bool(data.get("bipolar", True)),
            smooth=bool(data.get("smooth", True)),
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
        )


class RandomSweep(_TimedCVGeneratorBase):
    """Deterministic smooth random wandering CV generator."""

    def __init__(
        self,
        *,
        rate_hz: float = 2.0,
        smoothness: float = 0.85,
        depth: float = 1.0,
        bipolar: bool = True,
        seed: int = 42,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.rate_hz: float = max(0.01, float(rate_hz))
        self.smoothness: float = float(np.clip(smoothness, 0.0, 1.0))
        self.depth: float = float(depth)
        self.bipolar: bool = bool(bipolar)
        self.seed: int = int(seed)
        self.sample_rate: int = _validate_sample_rate(sample_rate, owner="RandomSweep")
        self._knot_seed: int = self.seed
        self._knot_rng: np.random.Generator = np.random.default_rng(self.seed)
        self._knots: np.ndarray = np.empty(0, dtype=np.float64)

    def _ensure_knots(self, num_knots: int) -> np.ndarray:
        """Incrementally grow the deterministic random knot table in O(N) total work."""
        if self._knot_seed != self.seed:
            self._knot_seed = self.seed
            self._knot_rng = np.random.default_rng(self.seed)
            self._knots = np.empty(0, dtype=np.float64)
        cur_len = self._knots.size
        if num_knots > cur_len:
            target_len = max(num_knots, cur_len * 2 if cur_len > 0 else num_knots)
            extra = self._knot_rng.uniform(-1.0, 1.0, size=target_len - cur_len)
            self._knots = (
                extra if cur_len == 0 else np.concatenate((self._knots, extra))
            )
        return self._knots

    def generate(self, num_samples: int, *, start_sample: int = 0) -> np.ndarray:
        """Evaluate ``num_samples`` of smooth deterministic random CV."""
        n = self._normalize_num_samples(num_samples)
        if n == 0:
            return self._empty_cv()
        total_span = n + max(0, int(start_sample))
        step_samples = max(1.0, float(self.sample_rate) / self.rate_hz)
        num_knots = math.ceil(total_span / step_samples) + 3
        knots = self._ensure_knots(num_knots)
        pos = (np.arange(n, dtype=np.float64) + float(start_sample)) / step_samples
        i0 = np.floor(pos).astype(np.int64)
        i1 = np.minimum(i0 + 1, num_knots - 1)
        frac = pos - i0
        cos_f = 0.5 - 0.5 * np.cos(np.pi * frac)
        interp_f = (1.0 - self.smoothness) * frac + self.smoothness * cos_f
        sig = (1.0 - interp_f) * knots[i0] + interp_f * knots[i1]
        if not self.bipolar:
            sig = 0.5 * (sig + 1.0)
        return (sig * self.depth).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return self._serialize_fields(
            rate_hz=self.rate_hz,
            smoothness=self.smoothness,
            depth=self.depth,
            bipolar=self.bipolar,
            seed=self.seed,
            sample_rate=self.sample_rate,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RandomSweep:
        return cls(
            rate_hz=float(data.get("rate_hz", 2.0)),
            smoothness=float(data.get("smoothness", 0.85)),
            depth=float(data.get("depth", 1.0)),
            bipolar=bool(data.get("bipolar", True)),
            seed=int(data.get("seed", 42)),
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
        )


class DXEnvelope(_EnvelopeCVBase):
    """4-stage DX7-style rate/level envelope generator (rates & levels in ``0..99``)."""

    def __init__(
        self,
        rates: Sequence[int] = (92, 48, 30, 58),
        levels: Sequence[int] = (99, 78, 55, 0),
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        if len(rates) != 4 or len(levels) != 4:
            raise ParameterValidationError(
                "DXEnvelope requires 4 rates and 4 levels (0..99)."
            )
        self.rates: tuple[int, int, int, int] = (
            int(np.clip(rates[0], 0, 99)),
            int(np.clip(rates[1], 0, 99)),
            int(np.clip(rates[2], 0, 99)),
            int(np.clip(rates[3], 0, 99)),
        )
        self.levels: tuple[int, int, int, int] = (
            int(np.clip(levels[0], 0, 99)),
            int(np.clip(levels[1], 0, 99)),
            int(np.clip(levels[2], 0, 99)),
            int(np.clip(levels[3], 0, 99)),
        )
        self.sample_rate: int = _validate_sample_rate(
            sample_rate, owner=type(self).__name__
        )

    @staticmethod
    def _rate_to_seconds(rate: int) -> float:
        # DX7-inspired exponential time mapping: 99 -> ~0.002s, 0 -> ~4.5s
        return float(0.002 * (2250.0 ** ((99.0 - float(rate)) / 99.0)))

    def generate(
        self, num_samples: int, *, gate_samples: int | None = None
    ) -> np.ndarray:
        """Generate a 4-stage DX envelope in ``[0, 1]``."""
        n = self._normalize_num_samples(num_samples)
        if n == 0:
            return self._empty_cv()
        gate = n if gate_samples is None else int(np.clip(gate_samples, 1, n))
        lv = [x / 99.0 for x in self.levels]
        d1 = max(1, int(self._rate_to_seconds(self.rates[0]) * self.sample_rate))
        d2 = max(1, int(self._rate_to_seconds(self.rates[1]) * self.sample_rate))
        d3 = max(1, int(self._rate_to_seconds(self.rates[2]) * self.sample_rate))
        d4 = max(1, int(self._rate_to_seconds(self.rates[3]) * self.sample_rate))

        env = np.empty(n, dtype=np.float64)
        cur = lv[3]
        idx = 0
        for dur, target in ((d1, lv[0]), (d2, lv[1]), (d3, lv[2])):
            if idx >= gate:
                break
            seg_end = min(gate, idx + dur)
            seg_len = seg_end - idx
            env[idx:seg_end] = np.linspace(cur, target, seg_len, endpoint=False)
            cur = cur + (target - cur) * (seg_len / float(dur))
            idx = seg_end
        if idx < gate:
            env[idx:gate] = lv[2]
            cur = lv[2]
        if gate < n:
            rel_len = n - gate
            rel_seg = min(rel_len, d4)
            env[gate : gate + rel_seg] = np.linspace(
                cur, lv[3], rel_seg, endpoint=False
            )
            if gate + rel_seg < n:
                env[gate + rel_seg :] = lv[3]
        return env.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return self._serialize_fields(
            rates=list(self.rates),
            levels=list(self.levels),
            sample_rate=self.sample_rate,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DXEnvelope:
        return cls(
            rates=[int(v) for v in data.get("rates", (92, 48, 30, 58))],
            levels=[int(v) for v in data.get("levels", (99, 78, 55, 0))],
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
        )


class DXPitchEG(DXEnvelope):
    """4-stage DX7-style pitch envelope outputting semitone offsets (level 50 = 0 st)."""

    def __init__(
        self,
        rates: Sequence[int] = (95, 70, 50, 60),
        levels: Sequence[int] = (62, 50, 50, 48),
        *,
        range_semitones: float = 12.0,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        super().__init__(rates=rates, levels=levels, sample_rate=sample_rate)
        self.range_semitones: float = float(range_semitones)

    def generate(
        self, num_samples: int, *, gate_samples: int | None = None
    ) -> np.ndarray:
        """Generate pitch offsets in semitones."""
        raw = super().generate(num_samples, gate_samples=gate_samples)
        centered = (raw.astype(np.float64) - (50.0 / 99.0)) * 2.0
        return (centered * self.range_semitones).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return self._serialize_fields(
            rates=list(self.rates),
            levels=list(self.levels),
            range_semitones=self.range_semitones,
            sample_rate=self.sample_rate,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DXPitchEG:
        return cls(
            rates=[int(v) for v in data.get("rates", (95, 70, 50, 60))],
            levels=[int(v) for v in data.get("levels", (62, 50, 50, 48))],
            range_semitones=float(data.get("range_semitones", 12.0)),
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
        )


class AnalogEG(_EnvelopeCVBase):
    """Analog-modeled ADSR envelope generator with exponential RC curvature."""

    def __init__(
        self,
        *,
        attack_s: float = 0.01,
        decay_s: float = 0.25,
        sustain: float = 0.65,
        release_s: float = 0.3,
        curve: float = 2.2,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.attack_s: float = max(0.001, float(attack_s))
        self.decay_s: float = max(0.001, float(decay_s))
        self.sustain: float = float(np.clip(sustain, 0.0, 1.0))
        self.release_s: float = max(0.002, float(release_s))
        self.curve: float = float(np.clip(curve, 0.5, 8.0))
        self.sample_rate: int = _validate_sample_rate(sample_rate, owner="AnalogEG")

    def generate(
        self, num_samples: int, *, gate_samples: int | None = None
    ) -> np.ndarray:
        """Generate an exponential ADSR envelope in ``[0, 1]``."""
        n = self._normalize_num_samples(num_samples)
        if n == 0:
            return self._empty_cv()
        gate = n if gate_samples is None else int(np.clip(gate_samples, 1, n))
        a_n = max(1, int(self.attack_s * self.sample_rate))
        d_n = max(1, int(self.decay_s * self.sample_rate))
        r_n = max(1, int(self.release_s * self.sample_rate))

        env = np.zeros(n, dtype=np.float64)
        # Attack: concave RC rise 1 - exp(-k*t)
        a_end = min(gate, a_n)
        u_a = np.linspace(0.0, 1.0, a_end, endpoint=False)
        denom_a = 1.0 - math.exp(-self.curve)
        env[:a_end] = (1.0 - np.exp(-self.curve * u_a)) / denom_a
        cur = float(env[a_end - 1]) if a_end > 0 else 1.0

        # Decay
        if a_end < gate:
            d_end = min(gate, a_end + d_n)
            u_d = np.linspace(0.0, 1.0, d_end - a_end, endpoint=False)
            dec = np.exp(-self.curve * u_d)
            dec = (dec - math.exp(-self.curve)) / denom_a
            env[a_end:d_end] = self.sustain + (cur - self.sustain) * dec
            cur = float(env[d_end - 1]) if d_end > a_end else self.sustain
            if d_end < gate:
                env[d_end:gate] = self.sustain
                cur = self.sustain

        # Release
        if gate < n:
            r_end = min(n, gate + r_n)
            u_r = np.linspace(0.0, 1.0, r_end - gate, endpoint=False)
            rel = np.exp(-self.curve * u_r)
            rel = (rel - math.exp(-self.curve)) / denom_a
            env[gate:r_end] = cur * rel
        return env.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return self._serialize_fields(
            attack_s=self.attack_s,
            decay_s=self.decay_s,
            sustain=self.sustain,
            release_s=self.release_s,
            curve=self.curve,
            sample_rate=self.sample_rate,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnalogEG:
        return cls(
            attack_s=float(data.get("attack_s", 0.01)),
            decay_s=float(data.get("decay_s", 0.25)),
            sustain=float(data.get("sustain", 0.65)),
            release_s=float(data.get("release_s", 0.3)),
            curve=float(data.get("curve", 2.2)),
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
        )


class CurveCV(_CVBlockBase):
    """Multi-segment breakpoint CV generator with per-segment curve tension."""

    def __init__(
        self,
        points: Sequence[tuple[float, float]] = ((0.0, 0.0), (0.35, 1.0), (1.0, 0.0)),
        curves: Sequence[float] | None = None,
        *,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        if len(points) < 2:
            raise ParameterValidationError("CurveCV requires at least 2 (t, v) points.")
        pts = sorted((float(t), float(v)) for t, v in points)
        self.points: tuple[tuple[float, float], ...] = tuple(pts)
        n_segs = len(pts) - 1
        if curves is None:
            self.curves: tuple[float, ...] = tuple(0.0 for _ in range(n_segs))
        else:
            c_list = [float(c) for c in curves]
            while len(c_list) < n_segs:
                c_list.append(0.0)
            self.curves = tuple(c_list[:n_segs])
        self.sample_rate: int = _validate_sample_rate(sample_rate, owner="CurveCV")

    def generate(self, num_samples: int) -> np.ndarray:
        """Render the normalized ``[0, 1]`` curve across ``num_samples``."""
        n = self._normalize_num_samples(num_samples)
        if n == 0:
            return self._empty_cv()
        t_axis = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float64)
        out = np.full(n, self.points[-1][1], dtype=np.float64)
        for seg_idx in range(len(self.points) - 1):
            t0, v0 = self.points[seg_idx]
            t1, v1 = self.points[seg_idx + 1]
            mask = (t_axis >= t0) & (
                t_axis <= t1 if seg_idx == len(self.points) - 2 else t_axis < t1
            )
            if not np.any(mask):
                continue
            span = max(1e-9, t1 - t0)
            u = np.clip((t_axis[mask] - t0) / span, 0.0, 1.0)
            c = self.curves[seg_idx]
            if abs(c) > 1e-4:
                shaped = (np.exp(c * u) - 1.0) / (math.exp(c) - 1.0)
            else:
                shaped = u
            out[mask] = v0 + (v1 - v0) * shaped
        return out.astype(np.float32)

    def evaluate(self, timeline: Any, num_samples: int, **kwargs: Any) -> np.ndarray:
        """Evaluate as a :class:`~vibewhl.core.modulation.ModulationGraph` modulator."""
        del timeline, kwargs
        return self.generate(num_samples)

    def to_dict(self) -> dict[str, Any]:
        return self._serialize_fields(
            points=[[float(t), float(v)] for t, v in self.points],
            curves=list(self.curves),
            sample_rate=self.sample_rate,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CurveCV:
        raw_pts = data.get("points", ((0.0, 0.0), (0.35, 1.0), (1.0, 0.0)))
        pts = [(float(p[0]), float(p[1])) for p in raw_pts]
        curves = data.get("curves")
        return cls(
            points=pts,
            curves=[float(c) for c in curves] if curves is not None else None,
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
        )


def _slew_limiter_kernel(
    arr: np.ndarray, a_up: float, a_dn: float, init_state: float
) -> tuple[np.ndarray, float]:
    n = arr.shape[0]
    out = np.empty(n, dtype=np.float32)
    y = init_state
    for i in range(n):
        x = arr[i]
        coeff = a_up if x >= y else a_dn
        y += coeff * (x - y)
        out[i] = y
    return out, y


class SlewLimiter(_SourceCVProcessorBase):
    """Asymmetric rise/fall portamento and slew-rate limiter for 1D CV signals."""

    def __init__(
        self,
        *,
        rise_s: float = 0.02,
        fall_s: float = 0.05,
        source: Any = None,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.rise_s: float = max(0.0, float(rise_s))
        self.fall_s: float = max(0.0, float(fall_s))
        self.source: Any = source
        self.sample_rate: int = _validate_sample_rate(sample_rate, owner="SlewLimiter")
        self._state: float = 0.0

    def reset(self, value: float = 0.0) -> None:
        self._state = float(value)

    def process(self, cv: np.ndarray) -> np.ndarray:
        """Smooth a 1D CV signal with separate rise and fall time constants."""
        arr = np.asarray(cv, dtype=np.float64).reshape(-1)
        n = arr.size
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        a_up = (
            1.0
            if self.rise_s <= 1e-6
            else 1.0 - math.exp(-1.0 / (self.rise_s * self.sample_rate))
        )
        a_dn = (
            1.0
            if self.fall_s <= 1e-6
            else 1.0 - math.exp(-1.0 / (self.fall_s * self.sample_rate))
        )
        from vibewhl.core.dsp import _get_jit_kernel

        kernel = _get_jit_kernel(_slew_limiter_kernel)
        out, y = kernel(
            np.ascontiguousarray(arr, dtype=np.float64),
            float(a_up),
            float(a_dn),
            float(self._state),
        )
        self._state = float(y)
        return np.asarray(out, dtype=np.float32)

    def evaluate(self, timeline: Any, num_samples: int, **kwargs: Any) -> np.ndarray:
        """Evaluate as a :class:`~vibewhl.core.modulation.ModulationGraph` modulator."""
        n, cv = self._resolve_source_cv(timeline, num_samples, kwargs)
        if n == 0 or cv is None:
            return self._empty_cv()
        prev_state = self._state
        try:
            self._state = 0.0
            return self.process(cv)
        finally:
            self._state = prev_state

    def to_dict(self) -> dict[str, Any]:
        return self._serialize_with_source(
            rise_s=self.rise_s,
            fall_s=self.fall_s,
            sample_rate=self.sample_rate,
        )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        _deserialize: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> SlewLimiter:
        src = cls._deserialize_optional_source(data, _deserialize)
        return cls(
            rise_s=float(data.get("rise_s", 0.02)),
            fall_s=float(data.get("fall_s", 0.05)),
            source=src,
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
        )


class PitchQuantizer(_SourceCVProcessorBase):
    """Quantizes continuous semitone or 1V/oct CV signals to a musical scale."""

    def __init__(
        self,
        *,
        root: int = 0,
        scale: str = "minor",
        volts_per_octave: bool = False,
        source: Any = None,
    ) -> None:
        sc = str(scale).strip().lower()
        if sc not in _SCALE_INTERVALS:
            valid = ", ".join(sorted(_SCALE_INTERVALS))
            raise ParameterValidationError(
                f"PitchQuantizer unknown scale {scale!r}. Valid: {valid}"
            )
        self.root: int = int(root) % 12
        self.scale: str = sc
        self.volts_per_octave: bool = bool(volts_per_octave)
        self.source: Any = source
        self._pcs: np.ndarray = np.array(
            sorted({(self.root + iv) % 12 for iv in _SCALE_INTERVALS[sc]}),
            dtype=np.float64,
        )
        self._candidates: np.ndarray = np.concatenate(
            [self._pcs - 12.0, self._pcs, self._pcs + 12.0]
        )
        self._midpoints: np.ndarray = 0.5 * (
            self._candidates[:-1] + self._candidates[1:]
        )

    def process(self, cv: np.ndarray) -> np.ndarray:
        """Quantize pitch CV values to nearest scale tone."""
        arr_in = np.asarray(cv)
        orig_shape = arr_in.shape
        n_total = arr_in.size
        if n_total == 0:
            return np.empty(orig_shape, dtype=np.float32)

        flat_in = arr_in.reshape(-1)
        out = np.empty(n_total, dtype=np.float32)
        chunk_size = 65536
        candidates = self._candidates
        midpoints = self._midpoints
        v_per_oct = self.volts_per_octave

        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            chunk = np.asarray(flat_in[start:end], dtype=np.float64)
            semitones = chunk * 12.0 if v_per_oct else chunk
            octaves = np.floor(semitones / 12.0)
            rem = semitones - octaves * 12.0
            best_idx = np.searchsorted(midpoints, rem, side="left")
            quant_semi = octaves * 12.0 + candidates[best_idx]
            if v_per_oct:
                quant_semi = quant_semi / 12.0
            out[start:end] = quant_semi.astype(np.float32)
        return out.reshape(orig_shape)

    def evaluate(self, timeline: Any, num_samples: int, **kwargs: Any) -> np.ndarray:
        """Evaluate as a :class:`~vibewhl.core.modulation.ModulationGraph` modulator."""
        n, cv = self._resolve_source_cv(timeline, num_samples, kwargs)
        if n == 0 or cv is None:
            return self._empty_cv()
        return self.process(cv)

    def to_dict(self) -> dict[str, Any]:
        return self._serialize_with_source(
            root=self.root,
            scale=self.scale,
            volts_per_octave=self.volts_per_octave,
        )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        _deserialize: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> PitchQuantizer:
        src = cls._deserialize_optional_source(data, _deserialize)
        return cls(
            root=int(data.get("root", 0)),
            scale=str(data.get("scale", "minor")),
            volts_per_octave=bool(data.get("volts_per_octave", False)),
            source=src,
        )


class SampleAndHold(_SourceCVProcessorBase):
    """Clocked or trigger-driven Sample-and-Hold CV processor."""

    def __init__(
        self,
        *,
        rate_hz: float = 8.0,
        seed: int = 42,
        source: Any = None,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.rate_hz: float = max(0.01, float(rate_hz))
        self.seed: int = int(seed)
        self.source: Any = source
        self.sample_rate: int = _validate_sample_rate(
            sample_rate, owner="SampleAndHold"
        )

    def process(
        self,
        cv: np.ndarray | None = None,
        *,
        num_samples: int | None = None,
        trigger: np.ndarray | None = None,
    ) -> np.ndarray:
        """Hold sampled values on rising trigger edges or internal clock ticks."""
        if cv is None:
            n = max(0, int(num_samples or 0))
            rng = np.random.default_rng(self.seed)
            src = rng.uniform(-1.0, 1.0, size=n)
        else:
            src = np.asarray(cv, dtype=np.float64).reshape(-1)
            n = src.size if num_samples is None else max(0, int(num_samples))
            if src.size < n:
                src = np.pad(src, (0, n - src.size), mode="edge")
            else:
                src = src[:n]
        if n == 0:
            return np.zeros(0, dtype=np.float32)

        if trigger is not None:
            trig = np.asarray(trigger, dtype=np.float64).reshape(-1)[:n]
            if trig.size < n:
                trig = np.pad(trig, (0, n - trig.size), mode="constant")
            edges = np.zeros(n, dtype=bool)
            edges[0] = True
            edges[1:] = (trig[1:] >= 0.5) & (trig[:-1] < 0.5)
        else:
            period = max(1, round(float(self.sample_rate) / self.rate_hz))
            edges = np.zeros(n, dtype=bool)
            edges[::period] = True

        idx = np.maximum.accumulate(np.where(edges, np.arange(n, dtype=np.intp), 0))
        return src[idx].astype(np.float32)

    def evaluate(self, timeline: Any, num_samples: int, **kwargs: Any) -> np.ndarray:
        """Evaluate as a :class:`~vibewhl.core.modulation.ModulationGraph` modulator."""
        n, cv = self._resolve_source_cv(
            timeline, num_samples, kwargs, default_zero=False
        )
        if n == 0:
            return self._empty_cv()
        trig = kwargs.get("trigger")
        trig_arr = (
            np.asarray(trig, dtype=np.float64).reshape(-1)
            if isinstance(trig, np.ndarray)
            else None
        )
        return self.process(cv, num_samples=n, trigger=trig_arr)

    def to_dict(self) -> dict[str, Any]:
        return self._serialize_with_source(
            rate_hz=self.rate_hz,
            seed=self.seed,
            sample_rate=self.sample_rate,
        )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        _deserialize: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> SampleAndHold:
        src = cls._deserialize_optional_source(data, _deserialize)
        return cls(
            rate_hz=float(data.get("rate_hz", 8.0)),
            seed=int(data.get("seed", 42)),
            source=src,
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
        )


class StateMorph(_CVBlockBase):
    """Interpolates smoothly across N named/indexed parameter state dictionaries."""

    def __init__(
        self,
        states: Sequence[Mapping[str, float]],
        *,
        morph: float = 0.0,
        smoothstep: bool = True,
    ) -> None:
        if len(states) < 2:
            raise ParameterValidationError(
                "StateMorph requires at least 2 parameter state dicts."
            )
        self.states: tuple[dict[str, float], ...] = tuple(
            {str(k): float(v) for k, v in st.items()} for st in states
        )
        self.morph: float = float(np.clip(morph, 0.0, 1.0))
        self.smoothstep: bool = bool(smoothstep)

    def evaluate(self, morph: float | None = None) -> dict[str, float]:
        """Return interpolated parameter dictionary at ``morph`` in ``[0, 1]``."""
        m = self.morph if morph is None else float(np.clip(morph, 0.0, 1.0))
        scaled = m * float(len(self.states) - 1)
        idx0 = min(len(self.states) - 2, math.floor(scaled))
        idx1 = idx0 + 1
        alpha = scaled - float(idx0)
        if self.smoothstep:
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        s0 = self.states[idx0]
        s1 = self.states[idx1]
        keys = sorted(set(s0) | set(s1))
        return {
            k: (1.0 - alpha) * s0.get(k, s1.get(k, 0.0))
            + alpha * s1.get(k, s0.get(k, 0.0))
            for k in keys
        }

    def as_modulator(self, param: str, *, morph: Any = None) -> StateMorphModulator:
        """Expose a single parameter key as a sample-accurate :class:`StateMorphModulator`."""
        return StateMorphModulator(self, param=param, morph=morph)

    def to_dict(self) -> dict[str, Any]:
        return self._serialize_fields(
            states=[dict(st) for st in self.states],
            morph=self.morph,
            smoothstep=self.smoothstep,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StateMorph:
        raw_states = data.get("states", ())
        return cls(
            states=[dict(st) for st in raw_states],
            morph=float(data.get("morph", 0.0)),
            smoothstep=bool(data.get("smoothstep", True)),
        )


class StateMorphModulator(_CVBlockBase):
    """ModulationGraph adapter exposing one parameter key of a :class:`StateMorph`."""

    def __init__(
        self,
        state_morph: StateMorph,
        *,
        param: str,
        morph: Any = None,
    ) -> None:
        if not isinstance(state_morph, StateMorph):
            raise ParameterValidationError(
                "StateMorphModulator requires a StateMorph instance."
            )
        key = str(param).strip()
        all_keys = {k for st in state_morph.states for k in st}
        if not key or key not in all_keys:
            raise LookupValidationError(
                f"StateMorphModulator unknown parameter {param!r}. "
                f"Available: {', '.join(sorted(all_keys))}"
            )
        self.state_morph: StateMorph = state_morph
        self.param: str = key
        self.morph: Any = morph

    def evaluate(self, timeline: Any, num_samples: int, **kwargs: Any) -> np.ndarray:
        """Evaluate the morphed parameter curve as a ``(num_samples,)`` float32 array."""
        n = self._normalize_num_samples(num_samples)
        if n == 0:
            return self._empty_cv()
        m_src = kwargs.get("morph", self.morph)
        if m_src is None:
            val = self.state_morph.evaluate()[self.param]
            return np.full(n, float(val), dtype=np.float32)
        if isinstance(m_src, (int, float, np.integer, np.floating)):
            val = self.state_morph.evaluate(float(m_src))[self.param]
            return np.full(n, float(val), dtype=np.float32)
        m_arr = _eval_optional_source(m_src, timeline, n, {})
        if m_arr is None:
            val = self.state_morph.evaluate()[self.param]
            return np.full(n, float(val), dtype=np.float32)
        m_clip = np.clip(m_arr.astype(np.float64), 0.0, 1.0)
        n_states = len(self.state_morph.states)
        scaled = m_clip * float(n_states - 1)
        idx0 = np.minimum(n_states - 2, np.floor(scaled).astype(np.int64))
        idx1 = idx0 + 1
        alpha = scaled - idx0.astype(np.float64)
        if self.state_morph.smoothstep:
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        vals = np.array(
            [
                float(
                    st.get(self.param, self.state_morph.states[0].get(self.param, 0.0))
                )
                for st in self.state_morph.states
            ],
            dtype=np.float64,
        )
        out = (1.0 - alpha) * vals[idx0] + alpha * vals[idx1]
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        payload = self._serialize_fields(
            state_morph=self.state_morph.to_dict(),
            param=self.param,
        )
        if self.morph is not None:
            if isinstance(self.morph, (int, float, np.integer, np.floating)):
                payload["morph"] = float(self.morph)
            else:
                payload["morph"] = _serialize_nested_mod(self.morph)
        return payload

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        _deserialize: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> StateMorphModulator:
        sm = StateMorph.from_dict(data["state_morph"])
        raw_morph = data.get("morph")
        morph: Any = None
        if isinstance(raw_morph, Mapping):
            morph = _deserialize_local_cv(raw_morph, _deserialize)
        elif raw_morph is not None:
            morph = float(raw_morph)
        return cls(sm, param=str(data["param"]), morph=morph)


# ------------------------------------------------------------------ AquanodeModularPatch


_MODULAR_PROCESSOR_REGISTRY: dict[str, Callable[..., Any]] = {}

MODULAR_AUDIO_PROCESSORS: tuple[str, ...] = (
    "osc_polyblep",
    "noise_gen",
    "svf_filter",
    "biquad_filter",
    "vca",
    "wavefolder",
    "mixer_audio",
    "pan_stereo",
    "delay_line",
    "midi_to_cv",
)

_VALID_OSC_WAVEFORMS: tuple[str, ...] = ("sine", "saw", "square", "pulse", "triangle")
_VALID_SVF_MODES: tuple[str, ...] = ("lp", "hp", "bp", "notch")
_VALID_BIQUAD_MODES: tuple[str, ...] = (
    "lp",
    "hp",
    "bp",
    "notch",
    "peak",
    "lowshelf",
    "highshelf",
)


def register_modular_processor(
    name: str, processor: Callable[..., Any]
) -> Callable[..., Any]:
    """Register a named modular node processor for JSON serialization."""
    key = str(name).strip()
    if not key:
        raise ParameterValidationError("Processor name must be non-empty.")
    if not callable(processor):
        raise ParameterValidationError(f"Processor '{key}' must be callable.")
    _MODULAR_PROCESSOR_REGISTRY[key] = processor
    return processor


def list_modular_processors(*, audio_only: bool = False) -> tuple[str, ...]:
    """Return sorted names of registered modular DSP processors."""
    if audio_only:
        return MODULAR_AUDIO_PROCESSORS
    return tuple(sorted(_MODULAR_PROCESSOR_REGISTRY))


def get_modular_processor(name: str) -> Callable[..., Any]:
    """Look up a registered modular DSP processor by name."""
    key = str(name).strip()
    if key not in _MODULAR_PROCESSOR_REGISTRY:
        raise LookupValidationError(
            f"Unknown modular processor {name!r}; available: {', '.join(sorted(_MODULAR_PROCESSOR_REGISTRY))}",
            valid_values=sorted(_MODULAR_PROCESSOR_REGISTRY),
        )
    return _MODULAR_PROCESSOR_REGISTRY[key]


def _eval_cv_block_instance(
    block: Any,
    inputs: Mapping[str, Any],
    block_size: int,
    pos: int,
    *,
    gate_samples: int | None = None,
) -> np.ndarray:
    """Evaluate a pre-instantiated CV block for one modular render block."""
    if isinstance(block, (SkewLFO, DrawLFO, RandomSweep)):
        return block.generate(block_size, start_sample=pos)
    if isinstance(block, (DXEnvelope, DXPitchEG, AnalogEG)):
        full = block.generate(pos + block_size, gate_samples=gate_samples)
        return full[pos : pos + block_size]
    if isinstance(block, CurveCV):
        full = block.generate(pos + block_size)
        return full[pos : pos + block_size]
    if isinstance(block, (SlewLimiter, PitchQuantizer)):
        cv_in = inputs.get("in", np.zeros(block_size, dtype=np.float32))
        return block.process(cv_in)
    if isinstance(block, SampleAndHold):
        cv_in = inputs.get("in")
        trig_in = inputs.get("trig")
        return block.process(cv_in, num_samples=block_size, trigger=trig_in)
    return np.zeros(block_size, dtype=np.float32)


def _cv_block_node_processor(
    inputs: Mapping[str, Any],
    block_size: int,
    pos: int,
    sr: int,
    params: Mapping[str, Any],
) -> np.ndarray:
    """Built-in serializable processor that evaluates a serialized CV block."""
    del sr
    block_data = params.get("block")
    if not isinstance(block_data, Mapping):
        return np.zeros(block_size, dtype=np.float32)
    block = _deserialize_local_cv(block_data)
    gate_samples = params.get("gate_samples")
    return _eval_cv_block_instance(
        block,
        inputs,
        block_size,
        pos,
        gate_samples=int(gate_samples) if gate_samples is not None else None,
    )


def _gain_cv_processor(
    inputs: Mapping[str, Any],
    block_size: int,
    pos: int,
    sr: int,
    params: Mapping[str, Any],
) -> np.ndarray:
    """Built-in serializable CV gain/offset processor."""
    del pos, sr
    cv_in = inputs.get("in", np.zeros(block_size, dtype=np.float32))
    arr = np.asarray(cv_in, dtype=np.float32).reshape(-1)
    if arr.size < block_size:
        arr = np.pad(arr, (0, block_size - arr.size))
    gain = float(params.get("gain", 1.0))
    offset = float(params.get("offset", 0.0))
    return (arr[:block_size] * gain + offset).astype(np.float32)


register_modular_processor("cv_block", _cv_block_node_processor)
register_modular_processor("gain_cv", _gain_cv_processor)

# Per-render context-local DSP state (isolated per process() call and thread-safe)
# so node.params remains 100% JSON-serializable without leaking global state.
_ACTIVE_RENDER_DSP_STATE: contextvars.ContextVar[dict[int, dict[str, Any]] | None] = (
    contextvars.ContextVar("_ACTIVE_RENDER_DSP_STATE", default=None)
)
_STANDALONE_DSP_STATE: contextvars.ContextVar[dict[int, dict[str, Any]] | None] = (
    contextvars.ContextVar("_STANDALONE_DSP_STATE", default=None)
)


def _get_dsp_state(params: Mapping[str, Any], pos: int) -> dict[str, Any]:
    active = _ACTIVE_RENDER_DSP_STATE.get()
    if active is not None:
        key = id(params)
        if pos == 0 or key not in active:
            active[key] = {}
        return active[key]
    # Fallback for direct standalone processor calls outside patch.process()
    standalone = _STANDALONE_DSP_STATE.get()
    if standalone is None:
        standalone = {}
        _STANDALONE_DSP_STATE.set(standalone)
    key = id(params)
    if pos == 0 or key not in standalone:
        if len(standalone) > 64:
            standalone.clear()
        standalone[key] = {}
    return standalone[key]


def _coerce_stereo_block(raw: Any, block_size: int) -> np.ndarray:
    if raw is None:
        return np.zeros((2, block_size), dtype=np.float32)
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 0:
        return np.full((2, block_size), float(arr), dtype=np.float32)
    if arr.ndim == 1:
        if arr.size < block_size:
            arr = np.pad(arr, (0, block_size - arr.size))
        mono = arr[:block_size]
        return np.vstack([mono, mono]).astype(np.float32, copy=False)
    if arr.shape[0] == 1:
        row = arr[0]
        if row.size < block_size:
            row = np.pad(row, (0, block_size - row.size))
        row = row[:block_size]
        return np.vstack([row, row]).astype(np.float32, copy=False)
    out = arr[:2, :block_size]
    if out.shape[1] < block_size:
        out = np.pad(out, ((0, 0), (0, block_size - out.shape[1])))
    return out.astype(np.float32, copy=False)


def _coerce_cv_block(raw: Any, block_size: int, default: float = 0.0) -> np.ndarray:
    if raw is None:
        return np.full(block_size, float(default), dtype=np.float32)
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 0:
        return np.full(block_size, float(arr), dtype=np.float32)
    if arr.ndim == 2:
        arr = 0.5 * (arr[0] + arr[min(1, arr.shape[0] - 1)])
    arr = arr.reshape(-1)
    if arr.size < block_size:
        arr = np.pad(arr, (0, block_size - arr.size), constant_values=float(default))
    return arr[:block_size].astype(np.float32, copy=False)


def _polyblep_residual(t: np.ndarray, dt: np.ndarray) -> np.ndarray:
    res = np.zeros_like(t, dtype=np.float64)
    safe_dt = np.maximum(dt, 1e-9)
    m1 = t < safe_dt
    if np.any(m1):
        u = t[m1] / safe_dt[m1]
        res[m1] = u + u - u * u - 1.0
    m2 = t > (1.0 - safe_dt)
    if np.any(m2):
        u = (t[m2] - 1.0) / safe_dt[m2]
        res[m2] = u * u + u + u + 1.0
    return res


def _osc_polyblep_processor(
    inputs: Mapping[str, Any],
    block_size: int,
    pos: int,
    sr: int,
    params: Mapping[str, Any],
) -> np.ndarray:
    """PolyBLEP band-limited oscillator (saw, square, pulse, triangle, sine)."""
    state = _get_dsp_state(params, pos)
    phase0 = float(state.get("phase", float(params.get("phase", 0.0))))
    waveform = str(params.get("waveform", "saw")).strip().lower()
    if waveform not in _VALID_OSC_WAVEFORMS:
        raise ParameterValidationError(
            f"Unknown osc_polyblep waveform {params.get('waveform')!r}; expected one of {_VALID_OSC_WAVEFORMS}",
            parameter="waveform",
            value=params.get("waveform"),
        )
    base_freq = validate_finite_float("freq_hz", params.get("freq_hz", 220.0))
    detune_cents = validate_finite_float(
        "detune_cents", params.get("detune_cents", 0.0)
    )
    pw = float(np.clip(validate_finite_float("pw", params.get("pw", 0.5)), 0.05, 0.95))
    gain = validate_finite_float("gain", params.get("gain", 0.5))
    fm_depth = validate_finite_float("fm_depth", params.get("fm_depth", 0.0))
    oct_scale = validate_finite_float(
        "pitch_cv_oct_per_unit", params.get("pitch_cv_oct_per_unit", 1.0)
    )

    pitch_cv = _coerce_cv_block(inputs.get("pitch"), block_size, default=0.0).astype(
        np.float64
    )
    freq = (
        base_freq
        * (2.0 ** (detune_cents / 1200.0))
        * np.power(2.0, np.clip(pitch_cv * oct_scale, -8.0, 8.0))
    )
    if "fm" in inputs and inputs["fm"] is not None:
        fm_sig = _coerce_cv_block(inputs.get("fm"), block_size, default=0.0).astype(
            np.float64
        )
        eff_fm = fm_depth if abs(fm_depth) > 1e-9 else 1.0
        freq = freq * (1.0 + eff_fm * fm_sig)
    freq = np.clip(freq, 1.0, 0.45 * float(sr))

    dt = freq / float(sr)
    phase_acc = phase0 + np.cumsum(dt)
    t = np.mod(phase_acc, 1.0)
    state["phase"] = float(phase_acc[-1] % 1.0) if block_size > 0 else phase0

    if waveform == "sine":
        sig = np.sin(2.0 * np.pi * t)
    elif waveform == "saw":
        sig = 2.0 * t - 1.0 - _polyblep_residual(t, dt)
    elif waveform in ("square", "pulse"):
        pw_arr = np.full(block_size, pw, dtype=np.float64)
        if "pw" in inputs and inputs["pw"] is not None:
            pw_cv = _coerce_cv_block(inputs.get("pw"), block_size, default=0.0).astype(
                np.float64
            )
            pw_arr = np.clip(pw_arr + 0.4 * pw_cv, 0.05, 0.95)
        sig = np.where(t < pw_arr, 1.0, -1.0)
        sig = sig + _polyblep_residual(t, dt)
        sig = sig - _polyblep_residual(np.mod(t - pw_arr, 1.0), dt)
    elif waveform == "triangle":
        sig = 4.0 * np.abs(t - 0.5) - 1.0
    else:
        sig = 2.0 * t - 1.0 - _polyblep_residual(t, dt)

    out = (sig * gain).astype(np.float32)
    return np.vstack([out, out])


def _noise_gen_processor(
    inputs: Mapping[str, Any],
    block_size: int,
    pos: int,
    sr: int,
    params: Mapping[str, Any],
) -> np.ndarray:
    """Deterministic white / pink / brown stereo noise generator."""
    del inputs, sr
    color = str(params.get("color", "white")).strip().lower()
    gain = float(params.get("gain", 0.25))
    seed = int(params.get("seed", 0))
    rng = np.random.default_rng(seed + pos * 7919 + 17)
    white = rng.standard_normal((2, block_size)).astype(np.float64)
    if color == "brown":
        from scipy.signal import lfilter

        state = _get_dsp_state(params, pos)
        zi = state.get("brown_zi")
        if zi is None:
            zi = np.zeros((2, 1), dtype=np.float64)
        out, zf = lfilter(
            np.array([0.12], dtype=np.float64),
            np.array([1.0, -0.98], dtype=np.float64),
            white,
            axis=1,
            zi=zi,
        )
        state["brown_zi"] = zf
        sig = np.clip(out, -1.5, 1.5)
    elif color == "pink":
        from scipy.signal import lfilter

        state = _get_dsp_state(params, pos)
        zi0 = state.get("pink_zi0", np.zeros((2, 1), dtype=np.float64))
        zi1 = state.get("pink_zi1", np.zeros((2, 1), dtype=np.float64))
        zi2 = state.get("pink_zi2", np.zeros((2, 1), dtype=np.float64))
        b0, zf0 = lfilter([0.029], [1.0, -0.997], white, axis=1, zi=zi0)
        b1, zf1 = lfilter([0.032], [1.0, -0.985], white, axis=1, zi=zi1)
        b2, zf2 = lfilter([0.048], [1.0, -0.950], white, axis=1, zi=zi2)
        state["pink_zi0"] = zf0
        state["pink_zi1"] = zf1
        state["pink_zi2"] = zf2
        sig = (b0 + b1 + b2 + 0.18 * white) * 1.4
    elif color == "white":
        sig = white
    else:
        raise ParameterValidationError(
            f"Unknown noise_gen color {params.get('color')!r}; expected one of ('white', 'pink', 'brown')",
            parameter="color",
            value=params.get("color"),
        )
    return (sig * gain).astype(np.float32)


def _svf_filter_2d_kernel(
    audio: np.ndarray,
    a1_arr: np.ndarray,
    a2_arr: np.ndarray,
    a3_arr: np.ndarray,
    k: float,
    mode_id: int,
    ic1: np.ndarray,
    ic2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = audio.shape[1]
    out = np.empty((2, n), dtype=np.float64)
    ic1_out = np.empty(2, dtype=np.float64)
    ic2_out = np.empty(2, dtype=np.float64)
    for ch in range(2):
        s1 = float(ic1[ch])
        s2 = float(ic2[ch])
        for i in range(n):
            v0 = float(audio[ch, i])
            v3 = v0 - s2
            v1 = float(a1_arr[i]) * s1 + float(a2_arr[i]) * v3
            v2 = s2 + float(a2_arr[i]) * s1 + float(a3_arr[i]) * v3
            s1 = 2.0 * v1 - s1
            s2 = 2.0 * v2 - s2
            if mode_id == 1:
                out[ch, i] = v0 - k * v1 - v2
            elif mode_id == 2:
                out[ch, i] = v1
            elif mode_id == 3:
                out[ch, i] = v0 - k * v1
            else:
                out[ch, i] = v2
        ic1_out[ch] = s1
        ic2_out[ch] = s2
    return out, ic1_out, ic2_out


def _svf_filter_processor(
    inputs: Mapping[str, Any],
    block_size: int,
    pos: int,
    sr: int,
    params: Mapping[str, Any],
) -> np.ndarray:
    """Cytomic stereo State Variable Filter (lp, hp, bp, notch)."""
    audio = _coerce_stereo_block(inputs.get("in"), block_size).astype(np.float64)
    mode = str(params.get("mode", "lp")).strip().lower()
    if mode not in _VALID_SVF_MODES:
        raise ParameterValidationError(
            f"Unknown svf_filter mode {params.get('mode')!r}; expected one of {_VALID_SVF_MODES}",
            parameter="mode",
            value=params.get("mode"),
        )
    base_cutoff = validate_finite_float("cutoff_hz", params.get("cutoff_hz", 2000.0))
    resonance = float(
        np.clip(
            validate_finite_float("resonance", params.get("resonance", 0.2)), 0.0, 0.98
        )
    )
    drive = float(max(0.1, validate_finite_float("drive", params.get("drive", 1.0))))
    oct_scale = validate_finite_float("cutoff_cv_oct", params.get("cutoff_cv_oct", 4.0))

    if drive != 1.0:
        audio = np.tanh(audio * drive) / math.tanh(drive)

    if block_size == 0:
        return np.zeros((2, 0), dtype=np.float32)

    k = 2.0 - 1.96 * resonance
    state = _get_dsp_state(params, pos)
    cutoff_raw = inputs.get("cutoff")

    if cutoff_raw is None:
        fc = float(np.clip(base_cutoff, 20.0, 0.45 * float(sr)))
        g = math.tan(math.pi * fc / float(sr))
        # Exact Cytomic SVF transfer function as a constant-coefficient biquad
        d0 = 1.0 + g * (g + k)
        a1_c = (2.0 * (g * g - 1.0)) / d0
        a2_c = (1.0 - g * (g - k)) / d0
        if mode == "hp":
            b0_c, b1_c, b2_c = 1.0 / d0, -2.0 / d0, 1.0 / d0
        elif mode == "bp":
            b0_c, b1_c, b2_c = g / d0, 0.0, -g / d0
        elif mode == "notch":
            b0_c, b1_c, b2_c = (
                (1.0 + g * g) / d0,
                (2.0 * (g * g - 1.0)) / d0,
                (1.0 + g * g) / d0,
            )
        else:
            b0_c, b1_c, b2_c = (g * g) / d0, (2.0 * g * g) / d0, (g * g) / d0
        from scipy.signal import lfilter

        zi = state.get("svf_zi")
        if zi is None:
            zi = np.zeros((2, 2), dtype=np.float64)
        out, zf = lfilter(
            np.array([b0_c, b1_c, b2_c], dtype=np.float64),
            np.array([1.0, a1_c, a2_c], dtype=np.float64),
            audio,
            axis=1,
            zi=zi,
        )
        state["svf_zi"] = zf
        return out.astype(np.float32)

    cutoff_cv = _coerce_cv_block(cutoff_raw, block_size, default=0.0).astype(np.float64)
    cutoff = np.clip(
        base_cutoff * np.power(2.0, np.clip(cutoff_cv * oct_scale, -6.0, 6.0)),
        20.0,
        0.45 * float(sr),
    )

    # Fast constant-block C path if cutoff CV is flat across this block
    c_min = float(np.min(cutoff))
    c_max = float(np.max(cutoff))
    if abs(c_max - c_min) <= 1e-6 * max(1.0, c_max):
        from scipy.signal import lfilter

        g = math.tan(math.pi * c_min / float(sr))
        d0 = 1.0 + g * (g + k)
        a1_c = (2.0 * (g * g - 1.0)) / d0
        a2_c = (1.0 - g * (g - k)) / d0
        if mode == "hp":
            b0_c, b1_c, b2_c = 1.0 / d0, -2.0 / d0, 1.0 / d0
        elif mode == "bp":
            b0_c, b1_c, b2_c = g / d0, 0.0, -g / d0
        elif mode == "notch":
            b0_c, b1_c, b2_c = (
                (1.0 + g * g) / d0,
                (2.0 * (g * g - 1.0)) / d0,
                (1.0 + g * g) / d0,
            )
        else:
            b0_c, b1_c, b2_c = (g * g) / d0, (2.0 * g * g) / d0, (g * g) / d0
        zi = state.get("svf_zi")
        if zi is None:
            zi = np.zeros((2, 2), dtype=np.float64)
        out, zf = lfilter(
            np.array([b0_c, b1_c, b2_c], dtype=np.float64),
            np.array([1.0, a1_c, a2_c], dtype=np.float64),
            audio,
            axis=1,
            zi=zi,
        )
        state["svf_zi"] = zf
        return out.astype(np.float32)

    ic1 = state.get("ic1", np.zeros(2, dtype=np.float64))
    ic2 = state.get("ic2", np.zeros(2, dtype=np.float64))
    g_arr = np.tan(np.pi * cutoff / float(sr))
    a1_arr = 1.0 / (1.0 + g_arr * (g_arr + k))
    a2_arr = g_arr * a1_arr
    a3_arr = g_arr * a2_arr

    mode_id = {"lp": 0, "hp": 1, "bp": 2, "notch": 3}[mode]
    from vibewhl.core.dsp import _get_jit_kernel

    svf_kernel = _get_jit_kernel(_svf_filter_2d_kernel)
    out, ic1_new, ic2_new = svf_kernel(
        np.ascontiguousarray(audio, dtype=np.float64),
        np.ascontiguousarray(a1_arr, dtype=np.float64),
        np.ascontiguousarray(a2_arr, dtype=np.float64),
        np.ascontiguousarray(a3_arr, dtype=np.float64),
        float(k),
        int(mode_id),
        np.ascontiguousarray(ic1, dtype=np.float64),
        np.ascontiguousarray(ic2, dtype=np.float64),
    )
    state["ic1"] = np.asarray(ic1_new, dtype=np.float64)
    state["ic2"] = np.asarray(ic2_new, dtype=np.float64)
    return np.asarray(out, dtype=np.float32)


def _biquad_filter_processor(
    inputs: Mapping[str, Any],
    block_size: int,
    pos: int,
    sr: int,
    params: Mapping[str, Any],
) -> np.ndarray:
    """RBJ stereo biquad filter (lp, hp, bp, notch, peak, lowshelf, highshelf)."""
    audio = _coerce_stereo_block(inputs.get("in"), block_size).astype(np.float64)
    mode = str(params.get("mode", "lp")).strip().lower()
    if mode not in _VALID_BIQUAD_MODES:
        raise ParameterValidationError(
            f"Unknown biquad_filter mode {params.get('mode')!r}; expected one of {_VALID_BIQUAD_MODES}",
            parameter="mode",
            value=params.get("mode"),
        )
    freq = validate_finite_float("freq_hz", params.get("freq_hz", 1500.0))
    if "cutoff" in inputs and inputs["cutoff"] is not None:
        cv_mean = float(
            np.mean(_coerce_cv_block(inputs.get("cutoff"), block_size, default=0.0))
        )
        freq = freq * (2.0 ** np.clip(cv_mean * 3.0, -5.0, 5.0))
    freq = float(np.clip(freq, 20.0, 0.45 * float(sr)))
    q = float(np.clip(validate_finite_float("q", params.get("q", 0.707)), 0.1, 20.0))
    gain_db = validate_finite_float("gain_db", params.get("gain_db", 0.0))

    if block_size == 0:
        return np.zeros((2, 0), dtype=np.float32)

    w0 = 2.0 * math.pi * freq / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    a_amp = 10.0 ** (gain_db / 40.0)

    if mode == "hp":
        b0, b1, b2 = (1.0 + cos_w0) * 0.5, -(1.0 + cos_w0), (1.0 + cos_w0) * 0.5
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif mode == "bp":
        b0, b1, b2 = alpha, 0.0, -alpha
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif mode == "notch":
        b0, b1, b2 = 1.0, -2.0 * cos_w0, 1.0
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif mode == "peak":
        b0, b1, b2 = 1.0 + alpha * a_amp, -2.0 * cos_w0, 1.0 - alpha * a_amp
        a0, a1, a2 = 1.0 + alpha / a_amp, -2.0 * cos_w0, 1.0 - alpha / a_amp
    elif mode == "lowshelf":
        sq = 2.0 * math.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + sq)
        b1 = 2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - sq)
        a0 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + sq
        a1 = -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - sq
    elif mode == "highshelf":
        sq = 2.0 * math.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + sq)
        b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - sq)
        a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + sq
        a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - sq
    else:  # lp
        b0, b1, b2 = (1.0 - cos_w0) * 0.5, 1.0 - cos_w0, (1.0 - cos_w0) * 0.5
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha

    b0 /= a0
    b1 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0

    from scipy.signal import lfilter

    state = _get_dsp_state(params, pos)
    zi = state.get("zi")
    if zi is None:
        zi = np.zeros((2, 2), dtype=np.float64)
    out, zf = lfilter(
        np.array([b0, b1, b2], dtype=np.float64),
        np.array([1.0, a1, a2], dtype=np.float64),
        audio,
        axis=1,
        zi=zi,
    )
    state["zi"] = zf
    return out.astype(np.float32)


def _vca_processor(
    inputs: Mapping[str, Any],
    block_size: int,
    pos: int,
    sr: int,
    params: Mapping[str, Any],
) -> np.ndarray:
    """Voltage-controlled amplifier (linear or exponential curve)."""
    del pos, sr
    audio = _coerce_stereo_block(inputs.get("in"), block_size)
    gain = float(params.get("gain", 1.0))
    bias = float(params.get("bias", 0.0))
    curve = str(params.get("curve", "linear")).strip().lower()
    default_cv = 1.0 if "cv" not in inputs or inputs["cv"] is None else 0.0
    cv = _coerce_cv_block(inputs.get("cv"), block_size, default=default_cv) + bias
    if curve == "exp":
        cv = np.sign(cv) * (cv * cv)
    return (audio * (cv * gain)[np.newaxis, :]).astype(np.float32)


def _wavefolder_processor(
    inputs: Mapping[str, Any],
    block_size: int,
    pos: int,
    sr: int,
    params: Mapping[str, Any],
) -> np.ndarray:
    """West-Coast sinusoidal wavefolder with symmetry and CV drive modulation."""
    del pos, sr
    audio = _coerce_stereo_block(inputs.get("in"), block_size)
    drive = float(max(0.5, float(params.get("drive", 2.5))))
    symmetry = float(params.get("symmetry", 0.0))
    mix = float(np.clip(float(params.get("mix", 1.0)), 0.0, 1.0))
    cv_depth = float(params.get("drive_cv_depth", 2.0))
    drive_arr = np.full(block_size, drive, dtype=np.float32)
    if "cv" in inputs and inputs["cv"] is not None:
        cv = _coerce_cv_block(inputs.get("cv"), block_size, default=0.0)
        drive_arr = np.maximum(0.5, drive_arr + cv * cv_depth)
    folded = np.sin(drive_arr[np.newaxis, :] * (audio + symmetry))
    return ((1.0 - mix) * audio + mix * folded).astype(np.float32)


def _mixer_audio_processor(
    inputs: Mapping[str, Any],
    block_size: int,
    pos: int,
    sr: int,
    params: Mapping[str, Any],
) -> np.ndarray:
    """Multi-input stereo audio mixer (ports: in, a, b, c, d)."""
    del pos, sr
    acc = np.zeros((2, block_size), dtype=np.float32)
    port_gains = (
        ("in", float(params.get("gain_in", 1.0))),
        ("a", float(params.get("gain_a", 1.0))),
        ("b", float(params.get("gain_b", 1.0))),
        ("c", float(params.get("gain_c", 1.0))),
        ("d", float(params.get("gain_d", 1.0))),
    )
    for port, g in port_gains:
        if port in inputs and inputs[port] is not None:
            acc += _coerce_stereo_block(inputs[port], block_size) * np.float32(g)
    acc *= np.float32(float(params.get("master_gain", 1.0)))
    if bool(params.get("soft_clip", False)):
        acc = np.tanh(acc).astype(np.float32)
    return acc


def _pan_stereo_processor(
    inputs: Mapping[str, Any],
    block_size: int,
    pos: int,
    sr: int,
    params: Mapping[str, Any],
) -> np.ndarray:
    """Constant-power stereo panner with CV pan modulation."""
    del pos, sr
    audio = _coerce_stereo_block(inputs.get("in"), block_size)
    base_pan = float(params.get("pan", 0.0))
    cv_depth = float(params.get("pan_cv_depth", 1.0))
    pan_arr = np.full(block_size, base_pan, dtype=np.float32)
    if "pan" in inputs and inputs["pan"] is not None:
        pan_arr = (
            pan_arr + _coerce_cv_block(inputs.get("pan"), block_size, 0.0) * cv_depth
        )
    pan_arr = np.clip(pan_arr, -1.0, 1.0)
    angle = (pan_arr + 1.0) * (0.25 * math.pi)
    g_l = np.cos(angle).astype(np.float32)
    g_r = np.sin(angle).astype(np.float32)
    return np.vstack([audio[0] * g_l, audio[1] * g_r])


def _delay_line_processor(
    inputs: Mapping[str, Any],
    block_size: int,
    pos: int,
    sr: int,
    params: Mapping[str, Any],
) -> np.ndarray:
    """Stereo feedback delay line with damping and dry/wet mix."""
    audio = _coerce_stereo_block(inputs.get("in"), block_size).astype(np.float64)
    raw_delay_ms = validate_finite_float("delay_ms", params.get("delay_ms", 180.0))
    if raw_delay_ms < 0.0:
        raise ParameterValidationError(
            f"delay_line delay_ms must be >= 0, got {raw_delay_ms}",
            parameter="delay_ms",
            value=raw_delay_ms,
        )
    raw_max_delay_ms = validate_finite_float(
        "max_delay_ms", params.get("max_delay_ms", 2000.0)
    )
    if raw_max_delay_ms < 0.0:
        raise ParameterValidationError(
            f"delay_line max_delay_ms must be >= 0, got {raw_max_delay_ms}",
            parameter="max_delay_ms",
            value=raw_max_delay_ms,
        )
    delay_ms = float(min(raw_delay_ms, 2000.0))
    feedback = float(
        np.clip(
            validate_finite_float("feedback", params.get("feedback", 0.35)), 0.0, 0.95
        )
    )
    mix = float(
        np.clip(validate_finite_float("mix", params.get("mix", 0.25)), 0.0, 1.0)
    )
    damping = float(
        np.clip(validate_finite_float("damping", params.get("damping", 0.2)), 0.0, 0.95)
    )
    max_delay_ms = max(delay_ms + 10.0, raw_max_delay_ms)

    if block_size == 0:
        return np.zeros((2, 0), dtype=np.float32)
    if delay_ms <= 0.0:
        return audio.astype(np.float32)

    buf_len = max(64, round(max_delay_ms * 0.001 * float(sr)) + 2)
    state = _get_dsp_state(params, pos)
    ring = state.get("ring")
    if ring is None or ring.shape[1] != buf_len:
        ring = np.zeros((2, buf_len), dtype=np.float64)
        state["ring"] = ring
        state["wp"] = 0
        state["lp_zi"] = np.zeros((2, 1), dtype=np.float64)

    wp = int(state["wp"])
    lp_zi = state["lp_zi"]
    d_samps = max(1, min(buf_len - 1, round(delay_ms * 0.001 * float(sr))))

    from scipy.signal import lfilter

    b_lp = np.array([1.0 - damping], dtype=np.float64)
    a_lp = np.array([1.0, -damping], dtype=np.float64)

    out = np.empty_like(audio)
    offset = 0
    while offset < block_size:
        step = min(d_samps, block_size - offset)
        rp = (wp - d_samps) % buf_len
        if rp + step <= buf_len:
            delayed = ring[:, rp : rp + step].copy()
        else:
            first = buf_len - rp
            delayed = np.concatenate([ring[:, rp:], ring[:, : step - first]], axis=1)

        if damping > 0.0:
            lp_out, lp_zi = lfilter(b_lp, a_lp, delayed, axis=1, zi=lp_zi)
        else:
            lp_out = delayed

        x_chunk = audio[:, offset : offset + step]
        fb_write = x_chunk + feedback * lp_out
        if wp + step <= buf_len:
            ring[:, wp : wp + step] = fb_write
        else:
            first = buf_len - wp
            ring[:, wp:] = fb_write[:, :first]
            ring[:, : step - first] = fb_write[:, first:]

        out[:, offset : offset + step] = (1.0 - mix) * x_chunk + mix * delayed
        wp = (wp + step) % buf_len
        offset += step

    state["wp"] = wp
    state["lp_zi"] = lp_zi
    return out.astype(np.float32)


def _midi_to_cv_processor(
    inputs: Mapping[str, Any],
    block_size: int,
    pos: int,
    sr: int,
    params: Mapping[str, Any],
) -> np.ndarray:
    """Convert MIDI voice parameters or NoteEvents to pitch (V/oct), gate, or velocity CV."""
    del inputs
    output = str(params.get("output", "pitch")).strip().lower()
    base_midi = float(params.get("base_midi", 60.0))
    pitch = float(params.get("pitch", base_midi))
    velocity = float(np.clip(float(params.get("velocity", 100.0)) / 127.0, 0.0, 1.0))
    gate_start = int(params.get("gate_start", 0))
    gate_end = int(params.get("gate_end", pos + block_size))
    del sr
    if output == "gate":
        idx = np.arange(pos, pos + block_size, dtype=np.int64)
        return np.where((idx >= gate_start) & (idx < gate_end), 1.0, 0.0).astype(
            np.float32
        )
    if output == "velocity":
        return np.full(block_size, velocity, dtype=np.float32)
    return np.full(block_size, (pitch - base_midi) / 12.0, dtype=np.float32)


register_modular_processor("osc_polyblep", _osc_polyblep_processor)
register_modular_processor("noise_gen", _noise_gen_processor)
register_modular_processor("svf_filter", _svf_filter_processor)
register_modular_processor("biquad_filter", _biquad_filter_processor)
register_modular_processor("vca", _vca_processor)
register_modular_processor("wavefolder", _wavefolder_processor)
register_modular_processor("mixer_audio", _mixer_audio_processor)
register_modular_processor("pan_stereo", _pan_stereo_processor)
register_modular_processor("delay_line", _delay_line_processor)
register_modular_processor("midi_to_cv", _midi_to_cv_processor)


@dataclass
class ModularNode:
    """One processing node inside an :class:`AquanodeModularPatch`."""

    node_id: str
    processor: Callable[..., Any]
    params: dict[str, Any] = field(default_factory=dict)
    signal_kind: SignalKind = "audio"
    processor_name: str | None = None

    def __post_init__(self) -> None:
        if not self.node_id or not str(self.node_id).strip():
            raise ParameterValidationError("ModularNode node_id must be non-empty.")
        if not callable(self.processor):
            raise ParameterValidationError(
                f"ModularNode '{self.node_id}' processor must be callable."
            )
        if self.signal_kind not in _VALID_SIGNAL_KINDS:
            raise ParameterValidationError(
                f"ModularNode signal_kind must be one of {_VALID_SIGNAL_KINDS}, got {self.signal_kind!r}"
            )
        if self.processor_name is None:
            for reg_name, reg_fn in _MODULAR_PROCESSOR_REGISTRY.items():
                if reg_fn is self.processor:
                    self.processor_name = reg_name
                    break


@dataclass
class ModularCable:
    """Directed connection between two nodes in an :class:`AquanodeModularPatch`."""

    src_node: str
    dst_node: str
    src_port: str = "out"
    dst_port: str = "in"
    signal_kind: SignalKind = "audio"
    gain: float = 1.0

    def __post_init__(self) -> None:
        if self.signal_kind not in _VALID_SIGNAL_KINDS:
            raise ParameterValidationError(
                f"ModularCable signal_kind must be one of {_VALID_SIGNAL_KINDS}, got {self.signal_kind!r}"
            )


def _feedback_stabilizer_1d_kernel(
    arr: np.ndarray,
    r: float,
    ceiling: float,
    x_prev: float,
    y_prev: float,
) -> tuple[np.ndarray, float, float]:
    n = arr.shape[0]
    out = np.empty(n, dtype=np.float32)
    inv_ceil = 1.0 / ceiling
    xp = x_prev
    yp = y_prev
    for i in range(n):
        x = float(arr[i])
        y = x - xp + r * yp
        xp = x
        yp = y
        out[i] = math.tanh(y * inv_ceil) * ceiling
    return out, xp, yp


def _feedback_stabilizer_2d_kernel(
    arr: np.ndarray,
    r: float,
    ceiling: float,
    x_prev: np.ndarray,
    y_prev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ch = arr.shape[0]
    n = arr.shape[1]
    out = np.empty((ch, n), dtype=np.float32)
    xp_out = np.empty(ch, dtype=np.float64)
    yp_out = np.empty(ch, dtype=np.float64)
    inv_ceil = 1.0 / ceiling
    for c in range(ch):
        xp = float(x_prev[c])
        yp = float(y_prev[c])
        for i in range(n):
            x = float(arr[c, i])
            y = x - xp + r * yp
            xp = x
            yp = y
            out[c, i] = math.tanh(y * inv_ceil) * ceiling
        xp_out[c] = xp
        yp_out[c] = yp
    return out, xp_out, yp_out


def _ensure_finite_f32(arr: np.ndarray) -> np.ndarray:
    """Return float32 array, skipping nan_to_num copy when all samples are finite."""
    a = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return a


class _FeedbackStabilizer:
    """1-pole DC-blocker + soft tanh limiter for feedback-loop cables."""

    def __init__(self, *, r: float = 0.995, ceiling: float = 0.95) -> None:
        self.r: float = float(r)
        self.ceiling: float = float(ceiling)
        self._x_prev: np.ndarray | None = None
        self._y_prev: np.ndarray | None = None

    def process(self, sig: np.ndarray) -> np.ndarray:
        from vibewhl.core.dsp import _get_jit_kernel

        arr = np.asarray(sig, dtype=np.float64)
        if arr.size == 0:
            return arr.astype(np.float32)
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        if arr.ndim == 1:
            x_prev = 0.0 if self._x_prev is None else float(self._x_prev[0])
            y_prev = 0.0 if self._y_prev is None else float(self._y_prev[0])
            kernel_1d = _get_jit_kernel(_feedback_stabilizer_1d_kernel)
            out, xp, yp = kernel_1d(
                np.ascontiguousarray(arr, dtype=np.float64),
                self.r,
                self.ceiling,
                x_prev,
                y_prev,
            )
            self._x_prev = np.array([float(xp)], dtype=np.float64)
            self._y_prev = np.array([float(yp)], dtype=np.float64)
            return np.asarray(out, dtype=np.float32)

        ch, _n = arr.shape
        if self._x_prev is None or self._x_prev.size != ch:
            self._x_prev = np.zeros(ch, dtype=np.float64)
            self._y_prev = np.zeros(ch, dtype=np.float64)
        assert self._y_prev is not None
        kernel_2d = _get_jit_kernel(_feedback_stabilizer_2d_kernel)
        out, xp_arr, yp_arr = kernel_2d(
            np.ascontiguousarray(arr, dtype=np.float64),
            self.r,
            self.ceiling,
            self._x_prev,
            self._y_prev,
        )
        self._x_prev = np.asarray(xp_arr, dtype=np.float64)
        self._y_prev = np.asarray(yp_arr, dtype=np.float64)
        return np.asarray(out, dtype=np.float32)


class AquanodeModularPatch:
    """Directed audio + CV + MIDI modular patch graph with feedback and genetics.

    Nodes are scheduled in topological order; cycles are broken automatically by
    marking back-edges as 1-block feedback cables protected by a DC-blocker and
    soft-limiter. Supports deterministic :meth:`mutate` and :meth:`breed`.
    """

    def __init__(
        self,
        *,
        name: str = "aquanode_patch",
        block_size: int = 256,
        sample_rate: int = SAMPLE_RATE,
        output_node: str | None = None,
    ) -> None:
        if int(block_size) < 1:
            raise ParameterValidationError(
                f"block_size must be >= 1, got {block_size!r}"
            )
        self.name: str = str(name)
        self.block_size: int = int(block_size)
        self.sample_rate: int = _validate_sample_rate(
            sample_rate, owner="AquanodeModularPatch"
        )
        self.output_node: str | None = output_node
        self._nodes: dict[str, ModularNode] = {}
        self._cables: list[ModularCable] = []

    @property
    def nodes(self) -> dict[str, ModularNode]:
        return dict(self._nodes)

    @property
    def cables(self) -> tuple[ModularCable, ...]:
        return tuple(self._cables)

    def add_node(
        self,
        node_id: str,
        processor: Callable[..., Any],
        *,
        params: Mapping[str, Any] | None = None,
        signal_kind: SignalKind = "audio",
        processor_name: str | None = None,
    ) -> AquanodeModularPatch:
        """Register a node in the patch."""
        node = ModularNode(
            node_id=node_id,
            processor=processor,
            params=dict(params or {}),
            signal_kind=signal_kind,
            processor_name=processor_name,
        )
        self._nodes[node_id] = node
        if self.output_node is None and signal_kind == "audio":
            self.output_node = node_id
        return self

    @classmethod
    def list_processors(cls, *, audio_only: bool = False) -> tuple[str, ...]:
        """Return registered modular processor names."""
        return list_modular_processors(audio_only=audio_only)

    @classmethod
    def get_processor(cls, name: str) -> Callable[..., Any]:
        """Look up a registered modular DSP processor callable by name."""
        return get_modular_processor(name)

    def add_processor_node(
        self,
        node_id: str,
        processor_name: str,
        *,
        params: Mapping[str, Any] | None = None,
        signal_kind: SignalKind | None = None,
    ) -> AquanodeModularPatch:
        """Add a built-in or registered modular DSP node by processor name."""
        proc = get_modular_processor(processor_name)
        key = str(processor_name).strip()
        if signal_kind is None:
            eff_kind: SignalKind = (
                "cv" if key in ("cv_block", "gain_cv", "midi_to_cv") else "audio"
            )
        else:
            eff_kind = signal_kind
        return self.add_node(
            node_id,
            proc,
            params=params,
            signal_kind=eff_kind,
            processor_name=key,
        )

    def add_cv_block(
        self,
        node_id: str,
        block: Any,
    ) -> AquanodeModularPatch:
        """Register a serializable CV block node inside the patch."""
        return self.add_node(
            node_id,
            _cv_block_node_processor,
            params={"block": _serialize_nested_mod(block)},
            signal_kind="cv",
            processor_name="cv_block",
        )

    def connect(
        self,
        src_node: str,
        dst_node: str,
        *,
        src_port: str = "out",
        dst_port: str = "in",
        signal_kind: SignalKind | None = None,
        gain: float = 1.0,
    ) -> AquanodeModularPatch:
        """Connect ``src_node`` -> ``dst_node`` via a typed cable."""
        if src_node not in self._nodes:
            raise LookupValidationError(f"Unknown source node '{src_node}'.")
        if dst_node not in self._nodes:
            raise LookupValidationError(f"Unknown destination node '{dst_node}'.")
        kind = self._nodes[src_node].signal_kind if signal_kind is None else signal_kind
        self._cables.append(
            ModularCable(
                src_node=src_node,
                dst_node=dst_node,
                src_port=src_port,
                dst_port=dst_port,
                signal_kind=kind,
                gain=float(gain),
            )
        )
        return self

    def schedule(self) -> tuple[list[str], set[int]]:
        """Compute topological execution order and identify feedback cable indices.

        Uses Kahn's algorithm; if cycles remain, greedily breaks cycles by marking
        incoming cables to the earliest remaining node as 1-block feedback edges.
        """
        node_ids = list(self._nodes)
        adj: dict[str, list[tuple[int, str]]] = {nid: [] for nid in node_ids}
        indeg: dict[str, int] = dict.fromkeys(node_ids, 0)
        feedback_indices: set[int] = set()

        for idx, cab in enumerate(self._cables):
            if cab.src_node == cab.dst_node:
                feedback_indices.add(idx)
                continue
            adj[cab.src_node].append((idx, cab.dst_node))
            indeg[cab.dst_node] += 1

        order: list[str] = []
        remaining = set(node_ids)
        while remaining:
            q: deque[str] = deque(
                nid for nid in node_ids if nid in remaining and indeg[nid] == 0
            )
            if not q:
                # Cycle detected: pick earliest remaining node and mark its incoming
                # edges from remaining nodes as 1-block feedback cables.
                chosen = next(nid for nid in node_ids if nid in remaining)
                for idx, cab in enumerate(self._cables):
                    if (
                        idx not in feedback_indices
                        and cab.dst_node == chosen
                        and cab.src_node in remaining
                    ):
                        feedback_indices.add(idx)
                        indeg[chosen] = max(0, indeg[chosen] - 1)
                q.append(chosen)
            while q:
                cur = q.popleft()
                if cur not in remaining:
                    continue
                remaining.remove(cur)
                order.append(cur)
                for idx, nxt in adj[cur]:
                    if idx in feedback_indices or nxt not in remaining:
                        continue
                    indeg[nxt] -= 1
                    if indeg[nxt] == 0:
                        q.append(nxt)
        return order, feedback_indices

    def process(
        self,
        num_samples: int,
        *,
        midi_notes: Sequence[NoteEvent] | None = None,
    ) -> dict[str, Any]:
        """Execute the modular graph block-by-block and return outputs per node."""
        total = max(0, int(num_samples))
        order, feedback_indices = self.schedule()
        if total == 0:
            return {
                nid: (
                    np.zeros((2, 0), dtype=np.float32)
                    if self._nodes[nid].signal_kind == "audio"
                    else (
                        np.zeros(0, dtype=np.float32)
                        if self._nodes[nid].signal_kind == "cv"
                        else []
                    )
                )
                for nid in order
            }

        incoming: dict[str, list[tuple[int, ModularCable]]] = {nid: [] for nid in order}
        for idx, cab in enumerate(self._cables):
            incoming[cab.dst_node].append((idx, cab))

        stabilizers: dict[int, _FeedbackStabilizer] = {
            idx: _FeedbackStabilizer() for idx in feedback_indices
        }
        # Per-render compiled CV block session: instantiate each cv_block once per process() call
        compiled_cv_blocks: dict[str, Any] = {}
        precomputed_cv_blocks: dict[str, np.ndarray] = {}
        for nid in order:
            node = self._nodes[nid]
            if node.processor is _cv_block_node_processor:
                block_data = node.params.get("block")
                if isinstance(block_data, Mapping):
                    blk = _deserialize_local_cv(block_data)
                    compiled_cv_blocks[nid] = blk
                    if isinstance(blk, (DXEnvelope, DXPitchEG, AnalogEG)):
                        gs = node.params.get("gate_samples")
                        precomputed_cv_blocks[nid] = blk.generate(
                            total,
                            gate_samples=int(gs) if gs is not None else None,
                        )
                    elif isinstance(blk, CurveCV):
                        precomputed_cv_blocks[nid] = blk.generate(total)

        prev_block: dict[str, Any] = {}
        outputs: dict[str, Any] = {}
        for nid in order:
            kind = self._nodes[nid].signal_kind
            if kind == "audio":
                outputs[nid] = np.empty((2, total), dtype=np.float32)
            elif kind == "cv":
                outputs[nid] = np.empty(total, dtype=np.float32)
            else:
                outputs[nid] = []

        base_midi = list(midi_notes or ())
        _SAMPLE_EXACT_PROCS = {
            "osc_polyblep",
            "svf_filter",
            "vca",
            "wavefolder",
            "mixer_audio",
            "pan_stereo",
            "delay_line",
            "midi_to_cv",
            "cv_block",
            "gain_cv",
        }
        feedback_srcs = {self._cables[idx].src_node for idx in feedback_indices}
        acyclic_pre_set: set[str] = set()
        acyclic_order: list[str] = []
        cyclic_order: list[str] = []
        for nid in order:
            node = self._nodes[nid]
            is_sample_exact = node.processor_name in _SAMPLE_EXACT_PROCS or (
                node.processor_name == "biquad_filter"
                and not any(cab.dst_port == "cutoff" for _, cab in incoming[nid])
            )
            if (
                is_sample_exact
                and nid not in feedback_srcs
                and all(
                    (idx not in feedback_indices) and (cab.src_node in acyclic_pre_set)
                    for idx, cab in incoming[nid]
                )
            ):
                acyclic_pre_set.add(nid)
                acyclic_order.append(nid)
            else:
                cyclic_order.append(nid)

        render_state: dict[int, dict[str, Any]] = {}
        token = _ACTIVE_RENDER_DSP_STATE.set(render_state)
        try:
            # 1. Single-pass evaluation for the maximal upstream acyclic sample-exact subgraph
            for nid in acyclic_order:
                node = self._nodes[nid]
                inputs: dict[str, Any] = {}
                for _, cab in incoming[nid]:
                    raw_src = outputs[cab.src_node]
                    if cab.signal_kind in ("audio", "cv") and raw_src is not None:
                        gain_f = float(cab.gain)
                        if gain_f == 1.0:
                            val: Any = raw_src
                        else:
                            val = raw_src * np.float32(gain_f)
                    else:
                        val = raw_src

                    if cab.dst_port in inputs and cab.signal_kind in ("audio", "cv"):
                        inputs[cab.dst_port] = inputs[cab.dst_port] + val
                    elif cab.dst_port in inputs and cab.signal_kind == "midi":
                        inputs[cab.dst_port] = list(inputs[cab.dst_port]) + list(
                            val or ()
                        )
                    else:
                        inputs[cab.dst_port] = val

                if node.signal_kind == "midi" and "in" not in inputs:
                    inputs["in"] = base_midi

                precomp = precomputed_cv_blocks.get(nid)
                if precomp is not None:
                    res: Any = precomp
                else:
                    compiled_blk = compiled_cv_blocks.get(nid)
                    if compiled_blk is not None:
                        res = _eval_cv_block_instance(compiled_blk, inputs, total, 0)
                    else:
                        res = node.processor(
                            inputs,
                            total,
                            0,
                            self.sample_rate,
                            node.params,
                        )
                if node.signal_kind == "audio":
                    arr = _ensure_finite_f32(res)
                    if arr.ndim == 1:
                        arr = np.vstack([arr, arr])
                    outputs[nid][:, :total] = arr[:, :total]
                elif node.signal_kind == "cv":
                    arr = _ensure_finite_f32(
                        np.asarray(res, dtype=np.float32).reshape(-1)
                    )
                    outputs[nid][:total] = arr[:total]
                else:
                    outputs[nid] = list(res) if res is not None else []

            # 2. Block-rate loop only for cyclic / non-sample-exact nodes, with hoisted metadata
            if cyclic_order:
                bs = self.block_size
                sr = self.sample_rate
                cyclic_plan: list[
                    tuple[
                        str,
                        str,
                        Any,
                        dict[str, Any],
                        np.ndarray | None,
                        Any,
                        Any,
                        list[
                            tuple[
                                bool,
                                str,
                                str,
                                str,
                                np.float32,
                                bool,
                                _FeedbackStabilizer | None,
                                bool,
                                Any,
                            ]
                        ],
                    ]
                ] = []
                for nid in cyclic_order:
                    node = self._nodes[nid]
                    cab_specs: list[
                        tuple[
                            bool,
                            str,
                            str,
                            str,
                            np.float32,
                            bool,
                            _FeedbackStabilizer | None,
                            bool,
                            Any,
                        ]
                    ] = []
                    for idx, cab in incoming[nid]:
                        is_fb = idx in feedback_indices
                        gain_f = float(cab.gain)
                        src_is_acyclic = (not is_fb) and (
                            cab.src_node in acyclic_pre_set
                        )
                        cab_specs.append(
                            (
                                is_fb,
                                cab.src_node,
                                cab.dst_port,
                                str(cab.signal_kind),
                                np.float32(gain_f),
                                gain_f == 1.0,
                                stabilizers[idx] if is_fb else None,
                                src_is_acyclic,
                                outputs[cab.src_node] if src_is_acyclic else None,
                            )
                        )
                    cyclic_plan.append(
                        (
                            nid,
                            str(node.signal_kind),
                            node.processor,
                            node.params,
                            precomputed_cv_blocks.get(nid),
                            compiled_cv_blocks.get(nid),
                            outputs[nid],
                            cab_specs,
                        )
                    )

                pos = 0
                while pos < total:
                    cur_bs = min(bs, total - pos)
                    end_pos = pos + cur_bs
                    cur_block: dict[str, Any] = {}
                    for (
                        nid,
                        node_kind,
                        node_proc,
                        node_params,
                        precomp,
                        compiled_blk,
                        out_arr,
                        cab_specs,
                    ) in cyclic_plan:
                        inputs = {}
                        for (
                            is_fb,
                            src_node,
                            dst_port,
                            sig_kind,
                            gain_f32,
                            gain_is_one,
                            stab,
                            src_is_acyclic,
                            src_out_arr,
                        ) in cab_specs:
                            if is_fb:
                                raw_src = prev_block.get(src_node)
                                if raw_src is None:
                                    if sig_kind == "audio":
                                        val = np.zeros((2, cur_bs), dtype=np.float32)
                                    elif sig_kind == "cv":
                                        val = np.zeros(cur_bs, dtype=np.float32)
                                    else:
                                        val = []
                                elif sig_kind in ("audio", "cv"):
                                    arr = (
                                        raw_src
                                        if (
                                            isinstance(raw_src, np.ndarray)
                                            and raw_src.dtype == np.float32
                                        )
                                        else np.asarray(raw_src, dtype=np.float32)
                                    )
                                    if arr.ndim == 2 and arr.shape[1] != cur_bs:
                                        arr = (
                                            arr[:, :cur_bs]
                                            if arr.shape[1] > cur_bs
                                            else np.pad(
                                                arr,
                                                ((0, 0), (0, cur_bs - arr.shape[1])),
                                            )
                                        )
                                    elif arr.ndim == 1 and arr.size != cur_bs:
                                        arr = (
                                            arr[:cur_bs]
                                            if arr.size > cur_bs
                                            else np.pad(arr, (0, cur_bs - arr.size))
                                        )
                                    assert stab is not None
                                    val = stab.process(
                                        arr if gain_is_one else arr * gain_f32
                                    )
                                else:
                                    val = list(raw_src)
                            else:
                                if src_is_acyclic:
                                    if sig_kind == "audio":
                                        raw_src = src_out_arr[:, pos:end_pos]
                                    elif sig_kind == "cv":
                                        raw_src = src_out_arr[pos:end_pos]
                                    else:
                                        raw_src = src_out_arr
                                else:
                                    raw_src = cur_block.get(src_node)
                                if sig_kind in ("audio", "cv") and raw_src is not None:
                                    arr = (
                                        raw_src
                                        if (
                                            isinstance(raw_src, np.ndarray)
                                            and raw_src.dtype == np.float32
                                        )
                                        else np.asarray(raw_src, dtype=np.float32)
                                    )
                                    val = arr if gain_is_one else arr * gain_f32
                                else:
                                    val = raw_src

                            if dst_port in inputs and sig_kind in ("audio", "cv"):
                                inputs[dst_port] = inputs[dst_port] + val
                            elif dst_port in inputs and sig_kind == "midi":
                                inputs[dst_port] = list(inputs[dst_port]) + list(
                                    val or ()
                                )
                            else:
                                inputs[dst_port] = val

                        if node_kind == "midi" and "in" not in inputs:
                            inputs["in"] = base_midi

                        if precomp is not None:
                            res = precomp[pos:end_pos]
                        elif compiled_blk is not None:
                            res = _eval_cv_block_instance(
                                compiled_blk, inputs, cur_bs, pos
                            )
                        else:
                            res = node_proc(inputs, cur_bs, pos, sr, node_params)

                        if node_kind == "audio":
                            arr = _ensure_finite_f32(res)
                            if arr.ndim == 1:
                                arr = np.vstack([arr, arr])
                            out_arr[:, pos:end_pos] = arr[:, :cur_bs]
                            cur_block[nid] = out_arr[:, pos:end_pos]
                        elif node_kind == "cv":
                            arr_in = (
                                res.reshape(-1)
                                if (
                                    isinstance(res, np.ndarray)
                                    and res.dtype == np.float32
                                )
                                else np.asarray(res, dtype=np.float32).reshape(-1)
                            )
                            arr = _ensure_finite_f32(arr_in)
                            out_arr[pos:end_pos] = arr[:cur_bs]
                            cur_block[nid] = out_arr[pos:end_pos]
                        else:
                            cur_block[nid] = list(res) if res is not None else []
                            if pos == 0:
                                outputs[nid] = list(cur_block[nid])
                    prev_block = cur_block
                    pos = end_pos
        finally:
            _ACTIVE_RENDER_DSP_STATE.reset(token)

        return outputs

    def render(
        self,
        num_samples: int,
        *,
        output_node: str | None = None,
        midi_notes: Sequence[NoteEvent] | None = None,
        ceiling: float = 0.95,
    ) -> AudioBuffer:
        """Render the patch graph and return the designated audio node as ``AudioBuffer``."""
        target = output_node or self.output_node
        if target is None or target not in self._nodes:
            raise LookupValidationError(
                f"Output node {target!r} is not registered in patch '{self.name}'."
            )
        outputs = self.process(num_samples, midi_notes=midi_notes)
        raw = np.asarray(outputs[target], dtype=np.float32)
        if raw.ndim == 1:
            raw = np.vstack([raw, raw])
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        peak = float(np.max(np.abs(raw))) if raw.size else 0.0
        if peak > ceiling:
            raw = (np.tanh(raw / float(ceiling)) * float(ceiling)).astype(np.float32)
        return AudioBuffer(raw, sample_rate=self.sample_rate)

    def _shallow_clone(self) -> AquanodeModularPatch:
        """Fast shallow copy of node param dicts for per-voice rendering (no deep copy of cables/nested CV dicts)."""
        cloned = AquanodeModularPatch(
            name=self.name,
            block_size=self.block_size,
            sample_rate=self.sample_rate,
            output_node=self.output_node,
        )
        for nid, node in self._nodes.items():
            cloned._nodes[nid] = ModularNode(
                node_id=node.node_id,
                processor=node.processor,
                params=dict(node.params),
                signal_kind=node.signal_kind,
                processor_name=node.processor_name,
            )
        cloned._cables = list(self._cables)
        return cloned

    def clone(self) -> AquanodeModularPatch:
        """Return an independent copy of this patch."""
        cloned = AquanodeModularPatch(
            name=self.name,
            block_size=self.block_size,
            sample_rate=self.sample_rate,
            output_node=self.output_node,
        )
        for nid, node in self._nodes.items():
            cloned._nodes[nid] = ModularNode(
                node_id=node.node_id,
                processor=node.processor,
                params=copy.deepcopy(node.params),
                signal_kind=node.signal_kind,
                processor_name=node.processor_name,
            )
        cloned._cables = [copy.deepcopy(c) for c in self._cables]
        return cloned

    def as_modulator(
        self,
        node_id: str | None = None,
        *,
        midi_notes: Sequence[NoteEvent] | None = None,
    ) -> AquanodeModularPatchModulator:
        """Expose a CV or audio node of this patch as a :class:`ModulationGraph` modulator."""
        target = node_id if node_id is not None else self.output_node
        if target is None or target not in self._nodes:
            raise LookupValidationError(
                f"Node {target!r} is not registered in patch '{self.name}'."
            )
        return AquanodeModularPatchModulator(
            self, node_id=target, midi_notes=midi_notes
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize patch topology and registered node processors to JSON-safe dict."""
        nodes_payload: list[dict[str, Any]] = []
        for nid, node in self._nodes.items():
            proc_name = node.processor_name
            if proc_name is None or proc_name not in _MODULAR_PROCESSOR_REGISTRY:
                raise ParameterValidationError(
                    f"Cannot serialize AquanodeModularPatch node '{nid}': processor "
                    f"is not registered in _MODULAR_PROCESSOR_REGISTRY. Register it "
                    "with register_modular_processor() or use add_cv_block()."
                )
            nodes_payload.append(
                {
                    "node_id": node.node_id,
                    "processor_name": proc_name,
                    "params": copy.deepcopy(node.params),
                    "signal_kind": node.signal_kind,
                }
            )
        cables_payload = [
            {
                "src_node": c.src_node,
                "dst_node": c.dst_node,
                "src_port": c.src_port,
                "dst_port": c.dst_port,
                "signal_kind": c.signal_kind,
                "gain": float(c.gain),
            }
            for c in self._cables
        ]
        return {
            "type": "AquanodeModularPatch",
            "name": self.name,
            "block_size": self.block_size,
            "sample_rate": self.sample_rate,
            "output_node": self.output_node,
            "nodes": nodes_payload,
            "cables": cables_payload,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AquanodeModularPatch:
        """Reconstruct an :class:`AquanodeModularPatch` from a serialized dictionary."""
        if not isinstance(data, Mapping):
            raise TypeValidationError(
                f"AquanodeModularPatch.from_dict expects a mapping, got {type(data).__name__}",
                parameter="data",
                expected_type="Mapping",
                actual_type=type(data).__name__,
            )
        try:
            block_size = int(data.get("block_size", 256))
            sample_rate = int(data.get("sample_rate", SAMPLE_RATE))
        except (TypeError, ValueError) as exc:
            raise ParameterValidationError(
                f"Invalid AquanodeModularPatch header fields: {exc}"
            ) from exc
        raw_out = data.get("output_node")
        if raw_out is not None and not isinstance(raw_out, str):
            raise TypeValidationError(
                f"AquanodeModularPatch output_node must be a string or None, got {type(raw_out).__name__}",
                parameter="output_node",
            )
        patch = cls(
            name=str(data.get("name", "aquanode_patch")),
            block_size=block_size,
            sample_rate=sample_rate,
            output_node=raw_out,
        )
        raw_nodes = data.get("nodes", ())
        if not isinstance(raw_nodes, Sequence) or isinstance(raw_nodes, (str, bytes)):
            raise TypeValidationError(
                f"AquanodeModularPatch 'nodes' must be a sequence, got {type(raw_nodes).__name__}",
                parameter="nodes",
            )
        for idx, nd in enumerate(raw_nodes):
            if not isinstance(nd, Mapping):
                raise TypeValidationError(
                    f"AquanodeModularPatch node entry at index {idx} must be a mapping, got {type(nd).__name__}",
                    parameter="nodes",
                )
            if "node_id" not in nd or not isinstance(nd["node_id"], str):
                raise ParameterValidationError(
                    f"AquanodeModularPatch node entry at index {idx} is missing a valid string 'node_id'.",
                    parameter="nodes",
                )
            proc_name = str(nd.get("processor_name", "")).strip()
            if proc_name not in _MODULAR_PROCESSOR_REGISTRY:
                raise ParameterValidationError(
                    f"Unknown AquanodeModularPatch processor '{proc_name}'.",
                    parameter="processor_name",
                    value=proc_name,
                )
            raw_params = nd.get("params")
            if raw_params is None:
                node_params: dict[str, Any] = {}
            elif isinstance(raw_params, Mapping):
                node_params = dict(raw_params)
            else:
                raise TypeValidationError(
                    f"AquanodeModularPatch node '{nd['node_id']}' params must be a mapping, got {type(raw_params).__name__}",
                    parameter="params",
                )
            patch.add_node(
                nd["node_id"],
                _MODULAR_PROCESSOR_REGISTRY[proc_name],
                params=node_params,
                signal_kind=nd.get("signal_kind", "audio"),
                processor_name=proc_name,
            )
        raw_cables = data.get("cables", ())
        if not isinstance(raw_cables, Sequence) or isinstance(raw_cables, (str, bytes)):
            raise TypeValidationError(
                f"AquanodeModularPatch 'cables' must be a sequence, got {type(raw_cables).__name__}",
                parameter="cables",
            )
        for idx, cab in enumerate(raw_cables):
            if not isinstance(cab, Mapping):
                raise TypeValidationError(
                    f"AquanodeModularPatch cable entry at index {idx} must be a mapping, got {type(cab).__name__}",
                    parameter="cables",
                )
            if "src_node" not in cab or "dst_node" not in cab:
                raise ParameterValidationError(
                    f"AquanodeModularPatch cable entry at index {idx} must include 'src_node' and 'dst_node'.",
                    parameter="cables",
                )
            gain_val = validate_finite_float("gain", cab.get("gain", 1.0))
            patch.connect(
                str(cab["src_node"]),
                str(cab["dst_node"]),
                src_port=str(cab.get("src_port", "out")),
                dst_port=str(cab.get("dst_port", "in")),
                signal_kind=cab.get("signal_kind"),
                gain=gain_val,
            )
        return patch

    def mutate(self, *, amount: float = 0.15, seed: int = 0) -> AquanodeModularPatch:
        """Return a deterministically mutated variant of this patch."""
        amt = float(np.clip(amount, 0.0, 1.0))
        rng = np.random.default_rng(int(seed))
        child = self.clone()
        child.name = f"{self.name}_mut{int(seed)}"
        for node in child._nodes.values():
            for k, v in list(node.params.items()):
                if isinstance(v, bool):
                    continue
                if isinstance(v, (int, float)):
                    scale = max(abs(float(v)), 0.5)
                    delta = float(rng.uniform(-amt, amt)) * scale
                    new_v = float(v) + delta
                    if isinstance(v, int):
                        node.params[k] = round(new_v)
                    else:
                        node.params[k] = new_v
        for cab in child._cables:
            delta = float(rng.uniform(-amt, amt)) * max(abs(cab.gain), 0.25)
            cab.gain = float(np.clip(cab.gain + delta, -2.0, 2.0))
        return child

    @classmethod
    def breed(
        cls,
        patch_a: AquanodeModularPatch,
        patch_b: AquanodeModularPatch,
        *,
        ratio: float = 0.5,
        seed: int = 0,
    ) -> AquanodeModularPatch:
        """Breed two patches by interpolating shared node parameters and cable gains."""
        r = float(np.clip(ratio, 0.0, 1.0))
        rng = np.random.default_rng(int(seed))
        child = patch_a.clone()
        child.name = f"{patch_a.name}_x_{patch_b.name}"
        for nid, node_a in child._nodes.items():
            node_b = patch_b._nodes.get(nid)
            if node_b is None:
                continue
            for k in sorted(set(node_a.params) | set(node_b.params)):
                va = node_a.params.get(k)
                vb = node_b.params.get(k)
                if (
                    isinstance(va, (int, float))
                    and not isinstance(va, bool)
                    and isinstance(vb, (int, float))
                    and not isinstance(vb, bool)
                ):
                    interp = (1.0 - r) * float(va) + r * float(vb)
                    node_a.params[k] = (
                        round(interp)
                        if isinstance(va, int) and isinstance(vb, int)
                        else interp
                    )
                elif va is None or (vb is not None and float(rng.random()) < r):
                    node_a.params[k] = copy.deepcopy(vb)

        b_cables = {
            (c.src_node, c.dst_node, c.src_port, c.dst_port): c for c in patch_b._cables
        }
        for cab in child._cables:
            key = (cab.src_node, cab.dst_node, cab.src_port, cab.dst_port)
            if key in b_cables:
                cab.gain = (1.0 - r) * cab.gain + r * b_cables[key].gain
        return child


class AquanodeModularPatchModulator(_CVBlockBase):
    """ModulationGraph adapter exposing an :class:`AquanodeModularPatch` node as CV."""

    def __init__(
        self,
        patch: AquanodeModularPatch,
        *,
        node_id: str,
        midi_notes: Sequence[NoteEvent] | None = None,
    ) -> None:
        if not isinstance(patch, AquanodeModularPatch):
            raise ParameterValidationError(
                "AquanodeModularPatchModulator requires an AquanodeModularPatch instance."
            )
        if node_id not in patch.nodes:
            raise LookupValidationError(
                f"Node '{node_id}' is not registered in patch '{patch.name}'."
            )
        self.patch: AquanodeModularPatch = patch
        self.node_id: str = str(node_id)
        self.midi_notes: tuple[NoteEvent, ...] | None = (
            tuple(midi_notes) if midi_notes is not None else None
        )

    def evaluate(
        self,
        timeline: Any,
        num_samples: int,
        *,
        notes: Sequence[NoteEvent] | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Evaluate the target patch node as a 1D float32 control curve."""
        del timeline, kwargs
        n = self._normalize_num_samples(num_samples)
        if n == 0:
            return self._empty_cv()
        active_notes = notes if notes is not None else self.midi_notes
        outputs = self.patch.process(n, midi_notes=active_notes)
        raw = outputs[self.node_id]
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 2:
            arr = (0.5 * (arr[0] + arr[1])).astype(np.float32)
        arr = arr.reshape(-1)
        if arr.size < n:
            arr = np.pad(arr, (0, n - arr.size))
        return np.nan_to_num(arr[:n], nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )

    def to_dict(self) -> dict[str, Any]:
        return self._serialize_fields(
            patch=self.patch.to_dict(),
            node_id=self.node_id,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AquanodeModularPatchModulator:
        patch = AquanodeModularPatch.from_dict(data["patch"])
        return cls(patch, node_id=str(data["node_id"]))


__all__ = [
    "MODULAR_AUDIO_PROCESSORS",
    "AnalogEG",
    "AquanodeModularPatch",
    "AquanodeModularPatchModulator",
    "CurveCV",
    "DXEnvelope",
    "DXPitchEG",
    "DrawLFO",
    "ModularCable",
    "ModularNode",
    "PitchQuantizer",
    "RandomSweep",
    "SampleAndHold",
    "SignalKind",
    "SkewLFO",
    "SlewLimiter",
    "StateMorph",
    "StateMorphModulator",
    "get_modular_processor",
    "list_modular_processors",
    "register_modular_processor",
]
