"""Fluent, non-destructive MIDI FX chain (`MidiFXChain` & `MidiFXStage`).

Pure-Python, deterministic MIDI event transformers that operate on
``(notes, cc_events, pitch_bends)`` streams without mutating input
``Pattern`` or ``NoteEvent`` instances. Attachable to both ``PatternClip.midi_fx``
(evaluated first) and ``Track.midi_fx`` (evaluated second, before
``render_instrument_notes``).
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset

import numpy as np

from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent
from vibewhl.theory.harmony import CHORD_INTERVALS, Key

_UNSET: Any = object()

ArpMode = Literal["up", "down", "up_down", "down_up", "random", "as_played"]
QuantizeDirection = Literal["nearest", "down", "up"]

ALLOWED_MIDI_FX_STAGES: frozenset[str] = frozenset(
    {
        "arpeggiator",
        "chord_generator",
        "scale_quantizer",
        "velocity_processor",
        "note_length",
        "random_probability",
        "humanizer",
        "note_chop",
        "note_flam",
    }
)


def _is_midi_fx_json_safe(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_midi_fx_json_safe(item) for item in value)
    if isinstance(value, Mapping):
        return all(isinstance(k, str) and _is_midi_fx_json_safe(v) for k, v in value.items())
    return False


def _serialize_midi_fx_value(value: Any, stage_name: str, key: str) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Key):
        return f"{value.tonic} {value.mode}"
    if isinstance(value, (list, tuple)):
        return [_serialize_midi_fx_value(v, stage_name, key) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _serialize_midi_fx_value(v, stage_name, key) for k, v in value.items()}
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    raise ValueError(
        f"Cannot serialize parameter '{key}' of MidiFXChain stage '{stage_name}' "
        f"(unsupported type {type(value).__name__}) to JSON preset."
    )


# ------------------------------------------------------------------ Sanitization helpers


def _clamp_pitch(pitch: float) -> int:
    return max(0, min(127, round(float(pitch))))


def _clamp_velocity(velocity: float) -> int:
    return max(1, min(127, round(float(velocity))))


def _sanitize_notes(notes: Sequence[NoteEvent]) -> list[NoteEvent]:
    """Deep-copy and sanitize notes: clamp pitch 0..127, velocity 1..127, drop <=0 durations."""
    out: list[NoteEvent] = []
    for n in notes:
        dur = float(n.duration_beats)
        start = float(n.start_beat)
        if not (math.isfinite(start) and math.isfinite(dur)) or dur <= 0.0:
            continue
        out.append(
            n.model_copy(
                deep=True,
                update={
                    "pitch": _clamp_pitch(n.pitch),
                    "start_beat": max(0.0, start),
                    "duration_beats": dur,
                    "velocity": _clamp_velocity(n.velocity),
                },
            )
        )
    out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
    return out


def _copy_cc(cc_events: Sequence[CCEvent] | None) -> list[CCEvent]:
    if not cc_events:
        return []
    return [e.model_copy(deep=True) for e in cc_events]


def _copy_bends(pitch_bends: Sequence[PitchBendEvent] | None) -> list[PitchBendEvent]:
    if not pitch_bends:
        return []
    return [e.model_copy(deep=True) for e in pitch_bends]


def _derive_stage_seed(base_seed: int, stage_index: int) -> int:
    """Deterministically derive a stage seed from a chain seed and slot index."""
    return int((int(base_seed) * 1_000_003 + int(stage_index) * 97_531) & 0x7FFFFFFF)


# ------------------------------------------------------------------ Shared Piano Roll / MIDI Note Tools


def chop_notes(
    notes: Sequence[NoteEvent],
    *,
    step_beats: float = 0.25,
    gate: float = 0.85,
) -> list[NoteEvent]:
    """Slice each NoteEvent into rhythmic equal-length sub-notes (Piano Roll Chop tool)."""
    step = max(1e-4, float(step_beats))
    g = float(np.clip(gate, 0.1, 1.0))
    out: list[NoteEvent] = []
    for n in notes:
        t = float(n.start_beat)
        end = t + float(n.duration_beats)
        while t < end - 1e-6:
            dur = min(step, end - t) * g
            if dur > 0.0:
                out.append(
                    n.model_copy(
                        deep=True,
                        update={
                            "start_beat": max(0.0, t),
                            "duration_beats": dur,
                            "pitch": _clamp_pitch(n.pitch),
                            "velocity": _clamp_velocity(n.velocity),
                        },
                    )
                )
            t += step
    return out


def flam_notes(
    notes: Sequence[NoteEvent],
    *,
    offset_beats: float = 0.04,
    grace_velocity_scale: float = 0.62,
) -> list[NoteEvent]:
    """Prepend a softer grace note before each note (Piano Roll Flam tool)."""
    off = max(0.005, float(offset_beats))
    scale = float(np.clip(grace_velocity_scale, 0.1, 1.0))
    out: list[NoteEvent] = []
    for n in notes:
        g_start = max(0.0, float(n.start_beat) - off)
        g_vel = _clamp_velocity(n.velocity * scale)
        out.append(
            n.model_copy(
                deep=True,
                update={
                    "start_beat": g_start,
                    "duration_beats": off * 0.9,
                    "pitch": _clamp_pitch(n.pitch),
                    "velocity": g_vel,
                },
            )
        )
        out.append(
            n.model_copy(
                deep=True,
                update={
                    "pitch": _clamp_pitch(n.pitch),
                    "velocity": _clamp_velocity(n.velocity),
                },
            )
        )
    return sorted(out, key=lambda e: (e.start_beat, e.pitch))


def humanize_notes(
    notes: Sequence[NoteEvent],
    *,
    timing_beats: float = 0.015,
    velocity_range: int = 8,
    seed: int = 42,
) -> list[NoteEvent]:
    """Apply deterministic micro-timing and velocity humanization (Piano Roll Humanize tool)."""
    rng = np.random.default_rng(seed)
    out: list[NoteEvent] = []
    for n in notes:
        dt = float(rng.uniform(-timing_beats, timing_beats)) if timing_beats > 0 else 0.0
        dv = int(rng.integers(-velocity_range, velocity_range + 1)) if velocity_range > 0 else 0
        out.append(
            n.model_copy(
                deep=True,
                update={
                    "start_beat": max(0.0, float(n.start_beat) + dt),
                    "pitch": _clamp_pitch(n.pitch),
                    "velocity": _clamp_velocity(n.velocity + dv),
                },
            )
        )
    return out


# ------------------------------------------------------------------ Built-in MIDI FX Transform Functions


def _resolve_key(key: Key | str, mode: str) -> Key:
    if isinstance(key, Key):
        return key
    raw = str(key).strip()
    parts = raw.split(None, 1)
    if len(parts) == 2:
        return Key(parts[0], parts[1])
    return Key(raw, mode)


def _quantize_pitch_to_scale(
    pitch: int,
    pitch_classes: tuple[int, ...],
    direction: QuantizeDirection,
) -> int:
    pcs = set(pitch_classes)
    p = _clamp_pitch(pitch)
    if (p % 12) in pcs:
        return p
    if direction == "down":
        for cand in range(p - 1, -1, -1):
            if (cand % 12) in pcs:
                return cand
        for cand in range(p + 1, 128):
            if (cand % 12) in pcs:
                return cand
        return p
    if direction == "up":
        for cand in range(p + 1, 128):
            if (cand % 12) in pcs:
                return cand
        for cand in range(p - 1, -1, -1):
            if (cand % 12) in pcs:
                return cand
        return p
    # nearest (ties resolve down)
    best = min(
        (c for c in range(128) if (c % 12) in pcs),
        key=lambda c: (abs(c - p), c),
    )
    return int(best)


def _apply_scale_quantizer(
    notes: list[NoteEvent],
    *,
    key: Key | str = "C",
    mode: str = "major",
    direction: QuantizeDirection = "nearest",
    seed: int = 0,
) -> list[NoteEvent]:
    del seed
    if direction not in ("nearest", "down", "up"):
        raise ValueError(
            f"Unknown scale_quantizer direction {direction!r}. Valid: nearest, down, up"
        )
    resolved_key = _resolve_key(key, mode)
    pcs = resolved_key.pitch_classes
    return [
        n.model_copy(
            deep=True,
            update={"pitch": _quantize_pitch_to_scale(n.pitch, pcs, direction)},
        )
        for n in notes
    ]


def _resolve_chord_intervals(
    intervals: Sequence[int] | None,
    quality: str | None,
) -> tuple[int, ...]:
    if intervals is not None:
        return tuple(int(iv) for iv in intervals)
    if quality is not None:
        if quality in CHORD_INTERVALS:
            return CHORD_INTERVALS[quality]
        low = quality.lower()
        if low in CHORD_INTERVALS:
            return CHORD_INTERVALS[low]
        valid = ", ".join(sorted(k for k in CHORD_INTERVALS if k))
        raise ValueError(f"Unknown chord quality {quality!r}. Available: {valid}")
    return (0, 4, 7)


def _apply_chord_generator(
    notes: list[NoteEvent],
    *,
    intervals: Sequence[int] | None = None,
    quality: str | None = None,
    velocity_scale: float = 1.0,
    strum_beats: float = 0.0,
    seed: int = 0,
) -> list[NoteEvent]:
    del seed
    ivs = _resolve_chord_intervals(intervals, quality)
    vel_scale = max(0.0, float(velocity_scale))
    strum = max(0.0, float(strum_beats))
    out: list[NoteEvent] = []
    for n in notes:
        for idx, iv in enumerate(ivs):
            delay = idx * strum
            dur = float(n.duration_beats) - delay
            if dur <= 0.0:
                continue
            vel = n.velocity if iv == 0 else n.velocity * vel_scale
            out.append(
                n.model_copy(
                    deep=True,
                    update={
                        "pitch": _clamp_pitch(n.pitch + iv),
                        "start_beat": max(0.0, float(n.start_beat) + delay),
                        "duration_beats": dur,
                        "velocity": _clamp_velocity(vel),
                    },
                )
            )
    return out


def _apply_arpeggiator(
    notes: list[NoteEvent],
    *,
    rate_beats: float = 0.25,
    mode: ArpMode = "up",
    octaves: int = 1,
    gate: float = 0.85,
    chord_window_beats: float = 0.05,
    seed: int = 0,
) -> list[NoteEvent]:
    valid_modes = ("up", "down", "up_down", "down_up", "random", "as_played")
    if mode not in valid_modes:
        raise ValueError(
            f"Unknown arpeggiator mode {mode!r}. Valid: {', '.join(valid_modes)}"
        )
    if not notes:
        return []
    rate = max(1e-4, float(rate_beats))
    n_oct = max(1, int(octaves))
    g = float(np.clip(gate, 0.05, 1.0))
    window = max(0.0, float(chord_window_beats))
    rng = np.random.default_rng(seed)

    # Group notes that start within chord_window_beats into clusters.
    ordered = sorted(notes, key=lambda e: (e.start_beat, e.pitch, e.channel))
    clusters: list[list[NoteEvent]] = []
    for n in ordered:
        if clusters and (float(n.start_beat) - float(clusters[-1][0].start_beat)) <= window + 1e-9:
            clusters[-1].append(n)
        else:
            clusters.append([n])

    out: list[NoteEvent] = []
    for idx, cluster in enumerate(clusters):
        span_start = min(float(n.start_beat) for n in cluster)
        span_end = max(float(n.start_beat) + float(n.duration_beats) for n in cluster)
        if idx + 1 < len(clusters):
            next_start = min(float(n.start_beat) for n in clusters[idx + 1])
            if next_start > span_start:
                span_end = min(span_end, next_start)
        if span_end <= span_start + 1e-9:
            continue

        # Build base templates expanded across octaves.
        if mode == "as_played":
            base_items = list(cluster)
        else:
            base_items = sorted(cluster, key=lambda e: (e.pitch, e.start_beat))

        expanded: list[tuple[int, NoteEvent]] = []
        for oct_idx in range(n_oct):
            shift = oct_idx * 12
            for item in base_items:
                p = _clamp_pitch(item.pitch + shift)
                expanded.append((p, item))

        if mode == "down":
            pattern = list(reversed(expanded))
        elif mode == "up_down":
            pattern = expanded + list(reversed(expanded[1:-1])) if len(expanded) > 2 else list(expanded)
        elif mode == "down_up":
            rev = list(reversed(expanded))
            pattern = rev + list(reversed(rev[1:-1])) if len(rev) > 2 else rev
        else:
            pattern = expanded

        if not pattern:
            continue

        t = span_start
        step_idx = 0
        while t < span_end - 1e-6:
            if mode == "random":
                pick = int(rng.integers(0, len(pattern)))
                pitch, src = pattern[pick]
            else:
                pitch, src = pattern[step_idx % len(pattern)]
            dur = min(rate, span_end - t) * g
            if dur > 0.0:
                out.append(
                    src.model_copy(
                        deep=True,
                        update={
                            "pitch": _clamp_pitch(pitch),
                            "start_beat": max(0.0, t),
                            "duration_beats": dur,
                            "velocity": _clamp_velocity(src.velocity),
                        },
                    )
                )
            t += rate
            step_idx += 1
    return out


def _apply_velocity_processor(
    notes: list[NoteEvent],
    *,
    scale: float = 1.0,
    offset: int = 0,
    min_velocity: int = 1,
    max_velocity: int = 127,
    curve: float = 1.0,
    fixed: int | None = None,
    seed: int = 0,
) -> list[NoteEvent]:
    del seed
    lo = max(1, min(127, int(min_velocity)))
    hi = max(lo, min(127, int(max_velocity)))
    sc = float(scale)
    off = int(offset)
    cv = max(0.05, float(curve))
    out: list[NoteEvent] = []
    for n in notes:
        if fixed is not None:
            vel = max(lo, min(hi, int(fixed)))
        else:
            norm = max(0.0, min(1.0, float(n.velocity) / 127.0))
            shaped = (norm**cv) * 127.0
            vel = max(lo, min(hi, round(shaped * sc + off)))
        out.append(n.model_copy(deep=True, update={"velocity": vel}))
    return out


def _apply_note_length(
    notes: list[NoteEvent],
    *,
    scale: float = 1.0,
    fixed_beats: float | None = None,
    add_beats: float = 0.0,
    min_beats: float | None = None,
    max_beats: float | None = None,
    seed: int = 0,
) -> list[NoteEvent]:
    del seed
    sc = float(scale)
    add = float(add_beats)
    out: list[NoteEvent] = []
    for n in notes:
        dur = float(fixed_beats) if fixed_beats is not None else float(n.duration_beats) * sc + add
        if min_beats is not None:
            dur = max(dur, float(min_beats))
        if max_beats is not None:
            dur = min(dur, float(max_beats))
        if not math.isfinite(dur) or dur <= 0.0:
            continue
        out.append(n.model_copy(deep=True, update={"duration_beats": dur}))
    return out


def _apply_random_probability(
    notes: list[NoteEvent],
    *,
    probability: float = 1.0,
    velocity_jitter: int = 0,
    pitch_offsets: Sequence[int] | None = None,
    seed: int = 0,
) -> list[NoteEvent]:
    prob = float(np.clip(probability, 0.0, 1.0))
    v_jit = max(0, int(velocity_jitter))
    offsets = tuple(int(o) for o in pitch_offsets) if pitch_offsets else None
    rng = np.random.default_rng(seed)
    out: list[NoteEvent] = []
    for n in notes:
        if prob < 1.0 and float(rng.random()) >= prob:
            continue
        pitch = n.pitch
        if offsets:
            pitch += offsets[int(rng.integers(0, len(offsets)))]
        vel = n.velocity
        if v_jit > 0:
            vel += int(rng.integers(-v_jit, v_jit + 1))
        out.append(
            n.model_copy(
                deep=True,
                update={
                    "pitch": _clamp_pitch(pitch),
                    "velocity": _clamp_velocity(vel),
                },
            )
        )
    return out


def _apply_humanizer(
    notes: list[NoteEvent],
    *,
    timing_beats: float = 0.015,
    velocity_range: int = 8,
    seed: int = 42,
) -> list[NoteEvent]:
    return humanize_notes(
        notes,
        timing_beats=float(timing_beats),
        velocity_range=int(velocity_range),
        seed=int(seed),
    )


def _apply_note_chop(
    notes: list[NoteEvent],
    *,
    step_beats: float = 0.25,
    gate: float = 0.85,
    seed: int = 0,
) -> list[NoteEvent]:
    del seed
    return chop_notes(notes, step_beats=float(step_beats), gate=float(gate))


def _apply_note_flam(
    notes: list[NoteEvent],
    *,
    offset_beats: float = 0.04,
    grace_velocity_scale: float = 0.62,
    seed: int = 0,
) -> list[NoteEvent]:
    del seed
    return flam_notes(
        notes,
        offset_beats=float(offset_beats),
        grace_velocity_scale=float(grace_velocity_scale),
    )


# ------------------------------------------------------------------ MidiFXStage & MidiFXChain


def _invoke_custom_processor(
    fn: Callable[..., Any],
    notes: list[NoteEvent],
    cc_events: list[CCEvent],
    pitch_bends: list[PitchBendEvent],
    effective_seed: int,
) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
    """Invoke a custom user callable supporting (notes) or (notes, cc, bends) and optional seed."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    pos_params = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
    accepts_seed = "seed" in sig.parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params
    )
    kwargs: dict[str, Any] = {"seed": effective_seed} if accepts_seed else {}

    if has_var_pos or len(pos_params) >= 3:
        result = fn(notes, cc_events, pitch_bends, **kwargs)
    else:
        result = fn(notes, **kwargs)

    if isinstance(result, tuple) and len(result) == 3:
        out_notes, out_cc, out_bends = result
        return _sanitize_notes(out_notes), _copy_cc(out_cc), _copy_bends(out_bends)
    return _sanitize_notes(result), cc_events, pitch_bends


@dataclass
class MidiFXStage:
    """One slot in a ``MidiFXChain`` with ``enabled``, ``name``, ``seed``, and ``params``."""

    processor: Callable[..., Any]
    name: str = "stage"
    enabled: bool = True
    seed: int | None = None
    method_name: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    _is_builtin: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        if not self.name:
            self.name = "stage"
        if self.seed is not None:
            self.seed = int(self.seed)

    def set_enabled(self, enabled: bool) -> MidiFXStage:
        self.enabled = bool(enabled)
        return self

    def set_seed(self, seed: int | None) -> MidiFXStage:
        self.seed = None if seed is None else int(seed)
        return self

    def get_param(self, param: str) -> Any:
        if param not in self.params:
            avail = ", ".join(self.params) or "(none)"
            raise KeyError(
                f"MIDI FX stage '{self.name}' has no parameter '{param}'. Available: {avail}"
            )
        return self.params[param]

    def set_param(self, param: str, value: Any) -> MidiFXStage:
        if self._is_builtin and param not in self.params:
            avail = ", ".join(self.params) or "(none)"
            raise KeyError(
                f"MIDI FX stage '{self.name}' has no parameter '{param}'. Available: {avail}"
            )
        self.params[param] = value
        return self

    def inspect(self) -> dict[str, Any]:
        """Return a read-only dictionary snapshot of this stage's configuration."""
        return {
            "name": self.name,
            "enabled": self.enabled,
            "seed": self.seed,
            "method_name": self.method_name,
            "params": dict(self.params),
        }

    def process(
        self,
        notes: Sequence[NoteEvent],
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        *,
        seed: int | None = None,
    ) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
        """Run this stage on copies of the input event lists."""
        copied_notes = [n.model_copy(deep=True) for n in notes]
        copied_cc = _copy_cc(cc_events)
        copied_bends = _copy_bends(pitch_bends)
        if not self.enabled:
            return copied_notes, copied_cc, copied_bends

        effective_seed = (
            self.seed if self.seed is not None else (0 if seed is None else int(seed))
        )
        if self._is_builtin:
            out_notes = self.processor(copied_notes, seed=effective_seed, **self.params)
            return _sanitize_notes(out_notes), copied_cc, copied_bends

        return _invoke_custom_processor(
            self.processor,
            copied_notes,
            copied_cc,
            copied_bends,
            effective_seed,
        )

    def __call__(
        self,
        notes: Sequence[NoteEvent],
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        *,
        seed: int | None = None,
    ) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
        return self.process(notes, cc_events, pitch_bends, seed=seed)


class MidiFXChain:
    """Fluent, ordered MIDI FX chain operating non-destructively on MIDI event streams."""

    def __init__(self, *, seed: int = 0) -> None:
        self._stages: list[MidiFXStage] = []
        self.seed: int = int(seed)

    @property
    def stages(self) -> list[MidiFXStage]:
        """Public list of ``MidiFXStage`` slots (mutable ``enabled``/``seed``/``params``)."""
        return self._stages

    def __len__(self) -> int:
        return len(self._stages)

    def __getitem__(self, index: int | slice) -> Any:
        return self._stages[index]

    def __iter__(self) -> Iterator[MidiFXStage]:
        return iter(self._stages)

    def _resolve_stage_index(self, stage: int | str | MidiFXStage) -> int:
        if isinstance(stage, MidiFXStage):
            for i, st in enumerate(self._stages):
                if st is stage:
                    return i
            raise IndexError("MidiFXStage does not belong to this MidiFXChain")
        if isinstance(stage, (int, np.integer)):
            idx = int(stage)
            if idx < 0:
                idx += len(self._stages)
            if not (0 <= idx < len(self._stages)):
                raise IndexError(
                    f"MidiFXChain stage index {stage} out of range (len={len(self._stages)})"
                )
            return idx
        key = str(stage)
        if key.isdigit():
            return self._resolve_stage_index(int(key))
        for i, st in enumerate(self._stages):
            if st.name == key or st.method_name == key:
                return i
        avail = ", ".join(f"{i}:{st.name}" for i, st in enumerate(self._stages))
        raise KeyError(f"MidiFXChain has no stage named '{stage}'. Available: {avail}")

    def get_stage(self, stage: int | str | MidiFXStage) -> MidiFXStage:
        return self._stages[self._resolve_stage_index(stage)]

    def set_enabled(self, stage: int | str | MidiFXStage, enabled: bool) -> MidiFXChain:
        self.get_stage(stage).enabled = bool(enabled)
        return self

    def bypass(self, stage: int | str | MidiFXStage, bypassed: bool = True) -> MidiFXChain:
        """Bypass (disable) or re-enable a stage by index, name, or reference."""
        self.get_stage(stage).enabled = not bool(bypassed)
        return self

    def set_stage_param(
        self,
        stage: int | str | MidiFXStage,
        param: str,
        value: Any,
    ) -> MidiFXChain:
        self.get_stage(stage).set_param(param, value)
        return self

    def set_stage(
        self,
        stage: int | str | MidiFXStage,
        *,
        enabled: bool | None = None,
        seed: int | None = _UNSET,
        params: dict[str, Any] | None = None,
    ) -> MidiFXChain:
        slot = self.get_stage(stage)
        if enabled is not None:
            slot.enabled = bool(enabled)
        if seed is not _UNSET:
            slot.set_seed(seed)
        if params:
            for key, value in params.items():
                slot.set_param(key, value)
        return self

    set_stage_enabled = set_enabled
    configure_stage = set_stage

    def reorder(self, stage: int | str | MidiFXStage, to_index: int) -> MidiFXChain:
        """Move an existing stage to ``to_index``."""
        src_idx = self._resolve_stage_index(stage)
        dst_idx = int(to_index)
        if dst_idx < 0:
            dst_idx += len(self._stages)
        if not (0 <= dst_idx < len(self._stages)):
            raise IndexError(
                f"MidiFXChain target index {to_index} out of range (len={len(self._stages)})"
            )
        slot = self._stages.pop(src_idx)
        self._stages.insert(dst_idx, slot)
        return self

    move_stage = reorder

    def remove_stage(self, stage: int | str | MidiFXStage) -> MidiFXChain:
        idx = self._resolve_stage_index(stage)
        self._stages.pop(idx)
        return self

    def insert_stage(self, index: int, stage: MidiFXStage) -> MidiFXChain:
        if not isinstance(stage, MidiFXStage):
            raise TypeError(f"insert_stage() requires a MidiFXStage, got {type(stage).__name__}")
        self._stages.insert(int(index), stage)
        return self

    def inspect(self) -> list[dict[str, Any]]:
        """Return a structured list of stage metadata dictionaries."""
        return [{"index": i, **st.inspect()} for i, st in enumerate(self._stages)]

    def add_stage(
        self,
        fn: Callable[..., Any],
        *,
        enabled: bool = True,
        name: str | None = None,
        seed: int | None = None,
        params: dict[str, Any] | None = None,
    ) -> MidiFXChain:
        """Append a custom user callable stage to the MIDI FX chain."""
        if not callable(fn):
            raise TypeError(f"add_stage() requires a callable, got {type(fn).__name__}")
        raw_name = getattr(fn, "__name__", None)
        inferred = raw_name if raw_name and raw_name != "<lambda>" else type(fn).__name__
        self._stages.append(
            MidiFXStage(
                processor=fn,
                name=name or str(inferred),
                enabled=enabled,
                seed=seed,
                method_name=None,
                params=dict(params or {}),
                _is_builtin=False,
            )
        )
        return self

    def _add_builtin(
        self,
        fn: Callable[..., list[NoteEvent]],
        method_name: str,
        params: dict[str, Any],
        *,
        enabled: bool = True,
        name: str | None = None,
        seed: int | None = None,
    ) -> MidiFXChain:
        self._stages.append(
            MidiFXStage(
                processor=fn,
                name=name or method_name,
                enabled=enabled,
                seed=seed,
                method_name=method_name,
                params=params,
                _is_builtin=True,
            )
        )
        return self

    # -------------------------------------------------------------- Built-in fluent stages

    def arpeggiator(
        self,
        *,
        rate_beats: float = 0.25,
        mode: ArpMode = "up",
        octaves: int = 1,
        gate: float = 0.85,
        chord_window_beats: float = 0.05,
        enabled: bool = True,
        name: str | None = None,
        seed: int | None = None,
    ) -> MidiFXChain:
        """Arpeggiate simultaneous/clustered notes across octaves at ``rate_beats``."""
        return self._add_builtin(
            _apply_arpeggiator,
            "arpeggiator",
            {
                "rate_beats": float(rate_beats),
                "mode": mode,
                "octaves": int(octaves),
                "gate": float(gate),
                "chord_window_beats": float(chord_window_beats),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    arp = arpeggiator

    def chord_generator(
        self,
        *,
        intervals: Sequence[int] | None = None,
        quality: str | None = None,
        velocity_scale: float = 1.0,
        strum_beats: float = 0.0,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Stack chord intervals (explicit semitones or named ``quality``) onto each note."""
        _ = _resolve_chord_intervals(intervals, quality)
        return self._add_builtin(
            _apply_chord_generator,
            "chord_generator",
            {
                "intervals": None if intervals is None else tuple(int(iv) for iv in intervals),
                "quality": quality,
                "velocity_scale": float(velocity_scale),
                "strum_beats": float(strum_beats),
            },
            enabled=enabled,
            name=name,
        )

    chord = chord_generator

    def scale_quantizer(
        self,
        *,
        key: Key | str = "C",
        mode: str = "major",
        direction: QuantizeDirection = "nearest",
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Snap note pitches to a musical key/scale (nearest, down, or up)."""
        _ = _resolve_key(key, mode)
        if direction not in ("nearest", "down", "up"):
            raise ValueError(
                f"Unknown scale_quantizer direction {direction!r}. Valid: nearest, down, up"
            )
        return self._add_builtin(
            _apply_scale_quantizer,
            "scale_quantizer",
            {
                "key": key,
                "mode": mode,
                "direction": direction,
            },
            enabled=enabled,
            name=name,
        )

    scale = scale_quantizer

    def velocity_processor(
        self,
        *,
        scale: float = 1.0,
        offset: int = 0,
        min_velocity: int = 1,
        max_velocity: int = 127,
        curve: float = 1.0,
        fixed: int | None = None,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Scale, offset, curve-shape, clamp, or fix note velocities (1..127)."""
        return self._add_builtin(
            _apply_velocity_processor,
            "velocity_processor",
            {
                "scale": float(scale),
                "offset": int(offset),
                "min_velocity": int(min_velocity),
                "max_velocity": int(max_velocity),
                "curve": float(curve),
                "fixed": None if fixed is None else int(fixed),
            },
            enabled=enabled,
            name=name,
        )

    velocity = velocity_processor

    def note_length(
        self,
        *,
        scale: float = 1.0,
        fixed_beats: float | None = None,
        add_beats: float = 0.0,
        min_beats: float | None = None,
        max_beats: float | None = None,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Scale, shift, clamp, or fix note durations (drops <=0 duration notes safely)."""
        return self._add_builtin(
            _apply_note_length,
            "note_length",
            {
                "scale": float(scale),
                "fixed_beats": None if fixed_beats is None else float(fixed_beats),
                "add_beats": float(add_beats),
                "min_beats": None if min_beats is None else float(min_beats),
                "max_beats": None if max_beats is None else float(max_beats),
            },
            enabled=enabled,
            name=name,
        )

    def random_probability(
        self,
        *,
        probability: float = 1.0,
        velocity_jitter: int = 0,
        pitch_offsets: Sequence[int] | None = None,
        enabled: bool = True,
        name: str | None = None,
        seed: int | None = None,
    ) -> MidiFXChain:
        """Deterministically drop notes by probability and optionally jitter velocity/pitch."""
        return self._add_builtin(
            _apply_random_probability,
            "random_probability",
            {
                "probability": float(probability),
                "velocity_jitter": int(velocity_jitter),
                "pitch_offsets": (
                    None if pitch_offsets is None else tuple(int(o) for o in pitch_offsets)
                ),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    probability = random_probability

    def humanizer(
        self,
        *,
        timing_beats: float = 0.015,
        velocity_range: int = 8,
        enabled: bool = True,
        name: str | None = None,
        seed: int | None = None,
    ) -> MidiFXChain:
        """Apply deterministic micro-timing and velocity humanization."""
        return self._add_builtin(
            _apply_humanizer,
            "humanizer",
            {
                "timing_beats": float(timing_beats),
                "velocity_range": int(velocity_range),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    humanize = humanizer

    def note_chop(
        self,
        *,
        step_beats: float = 0.25,
        gate: float = 0.85,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Slice each note into rhythmic equal-length sub-notes."""
        return self._add_builtin(
            _apply_note_chop,
            "note_chop",
            {
                "step_beats": float(step_beats),
                "gate": float(gate),
            },
            enabled=enabled,
            name=name,
        )

    chop = note_chop

    def note_flam(
        self,
        *,
        offset_beats: float = 0.04,
        grace_velocity_scale: float = 0.62,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Prepend a softer grace note before each note."""
        return self._add_builtin(
            _apply_note_flam,
            "note_flam",
            {
                "offset_beats": float(offset_beats),
                "grace_velocity_scale": float(grace_velocity_scale),
            },
            enabled=enabled,
            name=name,
        )

    flam = note_flam

    # -------------------------------------------------------------- Execution

    def process(
        self,
        notes: Sequence[NoteEvent],
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        *,
        seed: int | None = None,
    ) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
        """Run all enabled stages in order on copies of the input event lists."""
        cur_notes = [n.model_copy(deep=True) for n in notes]
        cur_cc = _copy_cc(cc_events)
        cur_bends = _copy_bends(pitch_bends)
        base_seed = self.seed if seed is None else int(seed)

        for idx, stage in enumerate(self._stages):
            if not stage.enabled:
                continue
            stage_seed = (
                stage.seed if stage.seed is not None else _derive_stage_seed(base_seed, idx)
            )
            cur_notes, cur_cc, cur_bends = stage.process(
                cur_notes,
                cur_cc,
                cur_bends,
                seed=stage_seed,
            )
        return cur_notes, cur_cc, cur_bends

    def process_notes(
        self,
        notes: Sequence[NoteEvent],
        *,
        seed: int | None = None,
    ) -> list[NoteEvent]:
        """Convenience wrapper returning only the transformed ``NoteEvent`` list."""
        out_notes, _, _ = self.process(notes, seed=seed)
        return out_notes

    def __call__(
        self,
        notes: Sequence[NoteEvent],
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        *,
        seed: int | None = None,
    ) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
        return self.process(notes, cc_events, pitch_bends, seed=seed)

    # -------------------------------------------------------------- Preset serialization

    def to_preset(self, name: str | None = None, *, tags: list[str] | None = None) -> Preset:
        """Serialize this ``MidiFXChain`` to a lossless, JSON-safe ``kind='midi_fx_chain'`` Preset."""
        from vibewhl.core.presets import Preset

        serialized_stages: list[dict[str, Any]] = []
        for stage in self._stages:
            method_name = stage.method_name
            if not stage._is_builtin or not method_name or method_name not in ALLOWED_MIDI_FX_STAGES:
                raise ValueError(
                    f"Cannot serialize unregistered or custom MidiFXChain stage '{stage.name}' to Preset. "
                    "Use built-in declarative MidiFXChain stage methods."
                )
            stage_params: dict[str, Any] = {}
            for k, v in stage.params.items():
                if method_name == "scale_quantizer" and k == "key" and isinstance(v, Key):
                    stage_params["key"] = v.tonic
                    stage_params["mode"] = v.mode
                elif method_name == "scale_quantizer" and k == "mode" and isinstance(stage.params.get("key"), Key):
                    continue
                else:
                    stage_params[str(k)] = _serialize_midi_fx_value(v, method_name, str(k))
            serialized_stages.append(
                {
                    "method_name": method_name,
                    "name": stage.name,
                    "enabled": bool(stage.enabled),
                    "seed": None if stage.seed is None else int(stage.seed),
                    "params": stage_params,
                }
            )

        return Preset(
            name=name or "midi_fx_chain",
            kind="midi_fx_chain",
            tags=list(tags or []),
            params={
                "seed": int(self.seed),
                "stages": serialized_stages,
            },
        )

    @classmethod
    def from_preset(cls, preset: Preset) -> MidiFXChain:
        """Reconstruct a ``MidiFXChain`` from a ``kind='midi_fx_chain'`` ``Preset``."""
        if preset.kind != "midi_fx_chain":
            raise ValueError(
                f"Expected Preset kind='midi_fx_chain' for MidiFXChain.from_preset(), got '{preset.kind}'."
            )
        raw = dict(preset.params)
        chain_seed = int(raw.get("seed", 0))
        raw_stages = raw.get("stages", [])
        if not isinstance(raw_stages, list):
            raise TypeError(
                f"MidiFXChain preset '{preset.name}' field 'stages' must be a list."
            )

        chain = cls(seed=chain_seed)
        wrapper_keys = frozenset({"enabled", "name", "seed"})
        for idx, entry in enumerate(raw_stages):
            if not isinstance(entry, Mapping):
                raise TypeError(
                    f"MidiFXChain preset '{preset.name}' stage {idx} must be a mapping."
                )
            method_name = entry.get("method_name")
            if (
                not isinstance(method_name, str)
                or method_name.startswith("_")
                or method_name not in ALLOWED_MIDI_FX_STAGES
            ):
                valid = ", ".join(sorted(ALLOWED_MIDI_FX_STAGES))
                raise ValueError(
                    f"Unknown or disallowed MidiFXChain stage '{method_name}' in preset '{preset.name}'. "
                    f"Supported stages: {valid}"
                )

            raw_stage_params = entry.get("params", {})
            if not isinstance(raw_stage_params, Mapping):
                raise TypeError(
                    f"Invalid params for MidiFXChain stage '{method_name}' in preset '{preset.name}': "
                    "expected a mapping."
                )
            stage_params: dict[str, Any] = {}
            for key, value in raw_stage_params.items():
                if not isinstance(key, str):
                    raise TypeError(
                        f"Invalid parameter name {key!r} for MidiFXChain stage '{method_name}' "
                        f"in preset '{preset.name}'."
                    )
                if not _is_midi_fx_json_safe(value):
                    raise ValueError(
                        f"Non-JSON-safe parameter '{key}' for MidiFXChain stage '{method_name}' "
                        f"in preset '{preset.name}'."
                    )
                stage_params[key] = value

            method = getattr(chain, method_name)
            sig = inspect.signature(method)
            accepted = set(sig.parameters) - wrapper_keys
            unknown = sorted(set(stage_params) - accepted)
            if unknown:
                raise ValueError(
                    f"Unexpected parameter(s) {unknown} for MidiFXChain stage '{method_name}' "
                    f"in preset '{preset.name}'."
                )

            enabled = bool(entry.get("enabled", True))
            stage_name = entry.get("name")
            if stage_name is not None and not isinstance(stage_name, str):
                raise ValueError(
                    f"Invalid stage name {stage_name!r} for MidiFXChain stage '{method_name}' "
                    f"in preset '{preset.name}'."
                )
            stage_seed = entry.get("seed")
            try:
                method(**stage_params, enabled=enabled, name=stage_name)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid parameters for MidiFXChain stage '{method_name}' "
                    f"in preset '{preset.name}': {exc}"
                ) from exc
            if stage_seed is not None:
                chain.stages[-1].set_seed(int(stage_seed))

        return chain
