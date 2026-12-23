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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np

from vibewhl.core._chain_protocol import StageChainMixin
from vibewhl.core.catalog import Param
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent
from vibewhl.core.validation import ValidationIssue
from vibewhl.theory.harmony import CHORD_INTERVALS, Key

if TYPE_CHECKING:
    from vibewhl.core.presets import Preset

_UNSET: Any = object()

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

ArpMode = Literal["up", "down", "up_down", "down_up", "random", "as_played"]
QuantizeDirection = Literal["nearest", "down", "up"]
_VALID_ARP_MODES: tuple[str, ...] = (
    "up",
    "down",
    "up_down",
    "down_up",
    "random",
    "as_played",
)
_VALID_QUANTIZE_DIRECTIONS: tuple[str, ...] = ("nearest", "down", "up")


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
        dt = (
            float(rng.uniform(-timing_beats, timing_beats)) if timing_beats > 0 else 0.0
        )
        dv = (
            int(rng.integers(-velocity_range, velocity_range + 1))
            if velocity_range > 0
            else 0
        )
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


def _validate_finite_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite number, got {value!r}")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return val


def _validate_int_param(
    name: str,
    value: Any,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    ival = int(value)
    if min_value is not None and ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    if max_value is not None and ival > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return ival


def _validate_scale_quantizer_params(
    *,
    key: Any = "C",
    mode: Any = "major",
    direction: Any = "nearest",
    follow_key_map: Any = False,
) -> list[tuple[str, str, str]]:
    """Return list of (param_name, message, hint) errors for scale_quantizer."""
    errors: list[tuple[str, str, str]] = []
    if not isinstance(follow_key_map, bool):
        errors.append(
            (
                "follow_key_map",
                f"scale_quantizer follow_key_map must be bool, got {type(follow_key_map).__name__}",
                "Pass follow_key_map=True or False.",
            )
        )
    if direction not in _VALID_QUANTIZE_DIRECTIONS:
        valid = ", ".join(_VALID_QUANTIZE_DIRECTIONS)
        errors.append(
            (
                "direction",
                f"Unknown scale_quantizer direction {direction!r}. Valid: {valid}",
                f"Use one of: {valid}.",
            )
        )
    try:
        _resolve_key(key, mode)
    except (ValueError, TypeError) as exc:
        errors.append(
            (
                "key",
                str(exc),
                "Pass a valid Key or root note string (e.g. 'C', 'F#') with a valid scale mode (e.g. 'major', 'minor').",
            )
        )
    return errors


def _validate_chord_generator_params(
    *,
    intervals: Any = None,
    quality: Any = None,
    velocity_scale: Any = 1.0,
    strum_beats: Any = 0.0,
) -> list[tuple[str, str, str]]:
    """Return list of (param_name, message, hint) errors for chord_generator."""
    errors: list[tuple[str, str, str]] = []
    if intervals is not None and isinstance(intervals, (str, bytes)):
        errors.append(
            (
                "intervals",
                f"intervals must be a sequence of integers or None, got {type(intervals).__name__}.",
                "Pass a tuple/list of semitone offsets such as (0, 4, 7).",
            )
        )
    else:
        try:
            _resolve_chord_intervals(intervals, quality)
        except (ValueError, TypeError) as exc:
            valid = ", ".join(sorted(k for k in CHORD_INTERVALS if k))
            param_name = "intervals" if intervals is not None else "quality"
            errors.append(
                (
                    param_name,
                    str(exc),
                    f"Use intervals=(0, 4, 7) or a valid chord quality: {valid}.",
                )
            )
    try:
        _validate_finite_float("velocity_scale", velocity_scale, min_value=0.0)
    except (ValueError, TypeError) as exc:
        errors.append(
            ("velocity_scale", str(exc), "Set velocity_scale to a finite float >= 0.0.")
        )
    try:
        _validate_finite_float("strum_beats", strum_beats, min_value=0.0)
    except (ValueError, TypeError) as exc:
        errors.append(
            ("strum_beats", str(exc), "Set strum_beats to a finite float >= 0.0.")
        )
    return errors


def _validate_arpeggiator_params(
    *,
    rate_beats: Any = 0.25,
    mode: Any = "up",
    octaves: Any = 1,
    gate: Any = 0.85,
    chord_window_beats: Any = 0.05,
) -> list[tuple[str, str, str]]:
    """Return list of (param_name, message, hint) errors for arpeggiator."""
    errors: list[tuple[str, str, str]] = []
    if mode not in _VALID_ARP_MODES:
        valid = ", ".join(_VALID_ARP_MODES)
        errors.append(
            (
                "mode",
                f"Unknown arpeggiator mode {mode!r}. Valid: {valid}",
                f"Use one of: {valid}.",
            )
        )
    try:
        _validate_finite_float("rate_beats", rate_beats, strictly_positive=True)
    except (ValueError, TypeError) as exc:
        errors.append(
            (
                "rate_beats",
                str(exc),
                "Set rate_beats to a positive finite float (e.g. 0.25).",
            )
        )
    try:
        _validate_int_param("octaves", octaves, min_value=1)
    except (ValueError, TypeError) as exc:
        errors.append(("octaves", str(exc), "Set octaves to an integer >= 1."))
    try:
        _validate_finite_float("gate", gate, strictly_positive=True)
    except (ValueError, TypeError) as exc:
        errors.append(("gate", str(exc), "Set gate to a finite float in (0.0, 1.0]."))
    try:
        _validate_finite_float("chord_window_beats", chord_window_beats, min_value=0.0)
    except (ValueError, TypeError) as exc:
        errors.append(
            (
                "chord_window_beats",
                str(exc),
                "Set chord_window_beats to a finite float >= 0.0.",
            )
        )
    return errors


def _validate_velocity_processor_params(
    *,
    scale: Any = 1.0,
    offset: Any = 0,
    min_velocity: Any = 1,
    max_velocity: Any = 127,
    curve: Any = 1.0,
    fixed: Any = None,
) -> list[tuple[str, str, str]]:
    errors: list[tuple[str, str, str]] = []
    try:
        _validate_finite_float("scale", scale)
    except (ValueError, TypeError) as exc:
        errors.append(("scale", str(exc), "Set scale to a finite float."))
    try:
        _validate_int_param("offset", offset)
    except (ValueError, TypeError) as exc:
        errors.append(("offset", str(exc), "Set offset to an integer."))
    try:
        _validate_int_param("min_velocity", min_velocity, min_value=1, max_value=127)
    except (ValueError, TypeError) as exc:
        errors.append(
            ("min_velocity", str(exc), "Set min_velocity to an integer in 1..127.")
        )
    try:
        _validate_int_param("max_velocity", max_velocity, min_value=1, max_value=127)
    except (ValueError, TypeError) as exc:
        errors.append(
            ("max_velocity", str(exc), "Set max_velocity to an integer in 1..127.")
        )
    try:
        _validate_finite_float("curve", curve, strictly_positive=True)
    except (ValueError, TypeError) as exc:
        errors.append(
            ("curve", str(exc), "Set curve to a positive finite float (e.g. 1.0).")
        )
    if fixed is not None:
        try:
            _validate_int_param("fixed", fixed, min_value=1, max_value=127)
        except (ValueError, TypeError) as exc:
            errors.append(
                ("fixed", str(exc), "Set fixed to an integer in 1..127 or None.")
            )
    return errors


def _validate_note_length_params(
    *,
    scale: Any = 1.0,
    fixed_beats: Any = None,
    add_beats: Any = 0.0,
    min_beats: Any = None,
    max_beats: Any = None,
) -> list[tuple[str, str, str]]:
    errors: list[tuple[str, str, str]] = []
    for pname, val in (("scale", scale), ("add_beats", add_beats)):
        try:
            _validate_finite_float(pname, val)
        except (ValueError, TypeError) as exc:
            errors.append((pname, str(exc), f"Set {pname} to a finite float."))
    for pname, val in (
        ("fixed_beats", fixed_beats),
        ("min_beats", min_beats),
        ("max_beats", max_beats),
    ):
        if val is not None:
            try:
                _validate_finite_float(pname, val)
            except (ValueError, TypeError) as exc:
                errors.append(
                    (pname, str(exc), f"Set {pname} to a finite float or None.")
                )
    return errors


def _validate_random_probability_params(
    *,
    probability: Any = 1.0,
    velocity_jitter: Any = 0,
    pitch_offsets: Any = None,
) -> list[tuple[str, str, str]]:
    errors: list[tuple[str, str, str]] = []
    try:
        _validate_finite_float("probability", probability, min_value=0.0, max_value=1.0)
    except (ValueError, TypeError) as exc:
        errors.append(
            (
                "probability",
                str(exc),
                "Set probability to a finite float in [0.0, 1.0].",
            )
        )
    try:
        _validate_int_param("velocity_jitter", velocity_jitter, min_value=0)
    except (ValueError, TypeError) as exc:
        errors.append(
            ("velocity_jitter", str(exc), "Set velocity_jitter to an integer >= 0.")
        )
    if pitch_offsets is not None:
        if isinstance(pitch_offsets, (str, bytes)) or not isinstance(
            pitch_offsets, Sequence
        ):
            errors.append(
                (
                    "pitch_offsets",
                    f"pitch_offsets must be a sequence of integers or None, got {type(pitch_offsets).__name__}.",
                    "Pass a tuple/list of semitone offsets such as (0, 12) or None.",
                )
            )
        else:
            for item in pitch_offsets:
                try:
                    _validate_int_param("pitch_offsets", item)
                except (ValueError, TypeError) as exc:
                    errors.append(
                        (
                            "pitch_offsets",
                            str(exc),
                            "Ensure all entries in pitch_offsets are integers.",
                        )
                    )
                    break
    return errors


def _validate_humanizer_params(
    *,
    timing_beats: Any = 0.015,
    velocity_range: Any = 8,
) -> list[tuple[str, str, str]]:
    errors: list[tuple[str, str, str]] = []
    try:
        _validate_finite_float("timing_beats", timing_beats, min_value=0.0)
    except (ValueError, TypeError) as exc:
        errors.append(
            ("timing_beats", str(exc), "Set timing_beats to a finite float >= 0.0.")
        )
    try:
        _validate_int_param("velocity_range", velocity_range, min_value=0)
    except (ValueError, TypeError) as exc:
        errors.append(
            ("velocity_range", str(exc), "Set velocity_range to an integer >= 0.")
        )
    return errors


def _validate_note_chop_params(
    *,
    step_beats: Any = 0.25,
    gate: Any = 0.85,
) -> list[tuple[str, str, str]]:
    errors: list[tuple[str, str, str]] = []
    try:
        _validate_finite_float("step_beats", step_beats, strictly_positive=True)
    except (ValueError, TypeError) as exc:
        errors.append(
            ("step_beats", str(exc), "Set step_beats to a positive finite float.")
        )
    try:
        _validate_finite_float("gate", gate, strictly_positive=True)
    except (ValueError, TypeError) as exc:
        errors.append(
            ("gate", str(exc), "Set gate to a positive finite float in (0.0, 1.0].")
        )
    return errors


def _validate_note_flam_params(
    *,
    offset_beats: Any = 0.04,
    grace_velocity_scale: Any = 0.62,
) -> list[tuple[str, str, str]]:
    errors: list[tuple[str, str, str]] = []
    try:
        _validate_finite_float("offset_beats", offset_beats, strictly_positive=True)
    except (ValueError, TypeError) as exc:
        errors.append(
            ("offset_beats", str(exc), "Set offset_beats to a positive finite float.")
        )
    try:
        _validate_finite_float(
            "grace_velocity_scale", grace_velocity_scale, strictly_positive=True
        )
    except (ValueError, TypeError) as exc:
        errors.append(
            (
                "grace_velocity_scale",
                str(exc),
                "Set grace_velocity_scale to a positive finite float in (0.0, 1.0].",
            )
        )
    return errors


_BUILTIN_MIDI_FX_VALIDATORS: dict[str, Callable[..., list[tuple[str, str, str]]]] = {
    "arpeggiator": _validate_arpeggiator_params,
    "chord_generator": _validate_chord_generator_params,
    "scale_quantizer": _validate_scale_quantizer_params,
    "velocity_processor": _validate_velocity_processor_params,
    "note_length": _validate_note_length_params,
    "random_probability": _validate_random_probability_params,
    "humanizer": _validate_humanizer_params,
    "note_chop": _validate_note_chop_params,
    "note_flam": _validate_note_flam_params,
}


def _apply_scale_quantizer(
    notes: list[NoteEvent],
    *,
    key: Key | str = "C",
    mode: str = "major",
    direction: QuantizeDirection = "nearest",
    follow_key_map: bool = False,
    key_resolver: Callable[[float], Key | None] | None = None,
    seed: int = 0,
) -> list[NoteEvent]:
    del seed
    errs = _validate_scale_quantizer_params(
        key=key, mode=mode, direction=direction, follow_key_map=follow_key_map
    )
    if errs:
        raise ValueError(errs[0][1])
    fallback_key = _resolve_key(key, mode)
    fallback_pcs = fallback_key.pitch_classes
    out: list[NoteEvent] = []
    for n in notes:
        pcs = fallback_pcs
        if follow_key_map and key_resolver is not None:
            resolved = key_resolver(float(n.start_beat))
            if resolved is not None:
                pcs = resolved.pitch_classes
        out.append(
            n.model_copy(
                deep=True,
                update={"pitch": _quantize_pitch_to_scale(n.pitch, pcs, direction)},
            )
        )
    return out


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
    errs = _validate_arpeggiator_params(
        rate_beats=rate_beats,
        mode=mode,
        octaves=octaves,
        gate=gate,
        chord_window_beats=chord_window_beats,
    )
    if errs:
        raise ValueError(errs[0][1])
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
        if (
            clusters
            and (float(n.start_beat) - float(clusters[-1][0].start_beat))
            <= window + 1e-9
        ):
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
            pattern = (
                expanded + list(reversed(expanded[1:-1]))
                if len(expanded) > 2
                else list(expanded)
            )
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
        dur = (
            float(fixed_beats)
            if fixed_beats is not None
            else float(n.duration_beats) * sc + add
        )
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
        if p.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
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

    def validate(self, *, location: str = "midi_fx_stage") -> list[ValidationIssue]:
        """Preflight-validate this MIDI FX stage without processing MIDI or audio."""
        issues: list[ValidationIssue] = []
        if not callable(self.processor):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_midi_fx_processor",
                    location=location,
                    message=(
                        f"MIDI FX stage '{self.name}' processor of type "
                        f"{type(self.processor).__name__} is not callable."
                    ),
                    hint="Provide a callable MIDI FX processor.",
                )
            )
            return issues
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer))
        ):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_midi_fx_param",
                    location=f"{location}.seed",
                    message=f"MIDI FX stage '{self.name}' seed must be an integer or None, got {self.seed!r}.",
                    hint="Set seed to an integer or None.",
                )
            )
        if self._is_builtin and self.method_name is not None:
            validator = _BUILTIN_MIDI_FX_VALIDATORS.get(self.method_name)
            if validator is not None:
                try:
                    param_errors = validator(**self.params)
                except TypeError as exc:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            code="invalid_midi_fx_param",
                            location=location,
                            message=f"MIDI FX stage '{self.name}' has invalid parameters: {exc}",
                            hint="Check parameter names and values for this MIDI FX stage.",
                        )
                    )
                else:
                    for param_name, message, hint in param_errors:
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                code="invalid_midi_fx_param",
                                location=f"{location}.{param_name}",
                                message=message,
                                hint=hint,
                            )
                        )
        return issues

    def process(
        self,
        notes: Sequence[NoteEvent],
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        *,
        seed: int | None = None,
        key_resolver: Callable[[float], Key | None] | None = None,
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
            extra_kwargs: dict[str, Any] = {}
            if self.method_name == "scale_quantizer" and key_resolver is not None:
                extra_kwargs["key_resolver"] = key_resolver
            out_notes = self.processor(
                copied_notes, seed=effective_seed, **self.params, **extra_kwargs
            )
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


_MIDI_FX_STAGE_METHODS: frozenset[str] = frozenset(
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


class MidiFXChain(StageChainMixin[MidiFXStage]):
    """Fluent, ordered MIDI FX chain operating non-destructively on MIDI event streams."""

    def __init__(self, *, seed: int = 0) -> None:
        self._stages: list[MidiFXStage] = []
        self.seed: int = int(seed)

    @classmethod
    def stage_method_names(cls) -> frozenset[str]:
        """Return the read-only allowlist of built-in MIDI FX stage method names."""
        return _MIDI_FX_STAGE_METHODS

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

    def _coerce_stage(
        self,
        stage: Any,
        *,
        enabled: bool | None = None,
        seed: int | None = _UNSET,
        name: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> MidiFXStage:
        """Coerce a MidiFXStage, single-stage MidiFXChain, or callable into a MidiFXStage."""

        def _apply_overrides(slot: MidiFXStage) -> MidiFXStage:
            if enabled is not None:
                slot.enabled = bool(enabled)
            if seed is not _UNSET:
                slot.set_seed(seed)
            if name is not None:
                slot.name = str(name)
            if params:
                for key, value in params.items():
                    slot.set_param(key, value)
            return slot

        if isinstance(stage, MidiFXStage):
            return _apply_overrides(stage)
        if isinstance(stage, MidiFXChain):
            if len(stage._stages) != 1:
                raise ValueError(
                    f"Expected a single-stage MidiFXChain, got {len(stage._stages)} stages"
                )
            return _apply_overrides(stage._stages[0])
        if callable(stage):
            tmp = MidiFXChain()
            tmp.add_stage(
                stage,
                enabled=True if enabled is None else bool(enabled),
                name=name,
                seed=None if seed is _UNSET else seed,
                params=params,
            )
            return tmp._stages[0]
        raise TypeError(
            f"Expected MidiFXStage, single-stage MidiFXChain, or callable; "
            f"got {type(stage).__name__}"
        )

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

    set_stage_enabled = StageChainMixin.set_enabled
    configure_stage = set_stage

    def remove_stage(self, stage: int | str | MidiFXStage) -> MidiFXChain:
        idx = self._resolve_stage_index(stage)
        self._stages.pop(idx)
        return self

    def replace_stage(
        self,
        stage: int | str | MidiFXStage,
        new_stage: Any,
        *,
        enabled: bool | None = None,
        seed: int | None = _UNSET,
        name: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> MidiFXStage:
        """Replace an existing stage in place and return the replacement MidiFXStage."""
        idx = self._resolve_stage_index(stage)
        replacement = self._coerce_stage(
            new_stage,
            enabled=enabled,
            seed=seed,
            name=name,
            params=params,
        )
        self._stages[idx] = replacement
        return replacement

    def insert_stage(self, index: int, stage: MidiFXStage) -> MidiFXChain:
        if not isinstance(stage, MidiFXStage):
            raise TypeError(
                f"insert_stage() requires a MidiFXStage, got {type(stage).__name__}"
            )
        self._stages.insert(int(index), stage)
        return self

    def validate(self, *, location: str = "midi_fx") -> list[ValidationIssue]:
        """Preflight-validate all stages in this MIDI FX chain without running DSP."""
        issues: list[ValidationIssue] = []
        for idx, stage in enumerate(self._stages):
            if not isinstance(stage, MidiFXStage):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="invalid_midi_fx_stage",
                        location=f"{location}.stages[{idx}]",
                        message=(
                            f"MidiFXChain stage[{idx}] must be a MidiFXStage, "
                            f"got {type(stage).__name__}."
                        ),
                        hint="Add stages via MidiFXChain fluent methods or add_stage().",
                    )
                )
                continue
            issues.extend(
                stage.validate(location=f"{location}.stages[{idx}]({stage.name})")
            )
        return issues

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
        inferred = (
            raw_name if raw_name and raw_name != "<lambda>" else type(fn).__name__
        )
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
        rate_beats: Annotated[
            float,
            Param(
                min=1e-4,
                unit="beats",
                description="Step duration between arpeggiated notes",
            ),
        ] = 0.25,
        mode: Annotated[
            ArpMode,
            Param(description="Arpeggio note traversal order"),
        ] = "up",
        octaves: Annotated[
            int,
            Param(min=1, unit="octaves", description="Number of octaves to span"),
        ] = 1,
        gate: Annotated[
            float,
            Param(
                min=0.05,
                max=1.0,
                unit="ratio",
                description="Note duration fraction of each arpeggio step",
            ),
        ] = 0.85,
        chord_window_beats: Annotated[
            float,
            Param(
                min=0.0,
                unit="beats",
                description="Time window for grouping simultaneous notes into a chord cluster",
            ),
        ] = 0.05,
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
        intervals: Annotated[
            Sequence[int] | None,
            Param(
                unit="semitones",
                description="Explicit semitone intervals stacked onto each note",
            ),
        ] = None,
        quality: Annotated[
            str | None,
            Param(
                choices=tuple(sorted(CHORD_INTERVALS)),
                description="Named chord quality from CHORD_INTERVALS",
            ),
        ] = None,
        velocity_scale: Annotated[
            float,
            Param(
                min=0.0,
                unit="ratio",
                description="Velocity multiplier for generated chord tones",
            ),
        ] = 1.0,
        strum_beats: Annotated[
            float,
            Param(
                min=0.0,
                unit="beats",
                description="Delay between successive chord tones for strum effect",
            ),
        ] = 0.0,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Stack chord intervals (explicit semitones or named ``quality``) onto each note."""
        _ = _resolve_chord_intervals(intervals, quality)
        return self._add_builtin(
            _apply_chord_generator,
            "chord_generator",
            {
                "intervals": None
                if intervals is None
                else tuple(int(iv) for iv in intervals),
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
        key: Annotated[
            Key | str,
            Param(
                description="Musical key root (e.g. 'C', 'F# minor') or Key instance"
            ),
        ] = "C",
        mode: Annotated[
            str,
            Param(description="Scale mode name used when key does not include mode"),
        ] = "major",
        direction: Annotated[
            QuantizeDirection,
            Param(description="Direction to snap out-of-scale pitches"),
        ] = "nearest",
        follow_key_map: Annotated[
            bool,
            Param(
                description="Resolve active key dynamically from session KeyMap when available"
            ),
        ] = False,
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
                "follow_key_map": bool(follow_key_map),
            },
            enabled=enabled,
            name=name,
        )

    scale = scale_quantizer

    def velocity_processor(
        self,
        *,
        scale: Annotated[
            float,
            Param(unit="ratio", description="Velocity multiplier"),
        ] = 1.0,
        offset: Annotated[
            int,
            Param(
                unit="velocity",
                description="Signed velocity offset added after scaling",
            ),
        ] = 0,
        min_velocity: Annotated[
            int,
            Param(
                min=1,
                max=127,
                unit="velocity",
                description="Minimum output MIDI velocity",
            ),
        ] = 1,
        max_velocity: Annotated[
            int,
            Param(
                min=1,
                max=127,
                unit="velocity",
                description="Maximum output MIDI velocity",
            ),
        ] = 127,
        curve: Annotated[
            float,
            Param(min=0.05, description="Velocity response exponent"),
        ] = 1.0,
        fixed: Annotated[
            int | None,
            Param(
                min=1,
                max=127,
                unit="velocity",
                description="Fixed output MIDI velocity override",
            ),
        ] = None,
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
        scale: Annotated[
            float,
            Param(unit="ratio", description="Duration multiplier"),
        ] = 1.0,
        fixed_beats: Annotated[
            float | None,
            Param(
                min=0.0,
                unit="beats",
                description="Fixed note duration override in beats",
            ),
        ] = None,
        add_beats: Annotated[
            float,
            Param(unit="beats", description="Signed duration offset in beats"),
        ] = 0.0,
        min_beats: Annotated[
            float | None,
            Param(
                min=0.0,
                unit="beats",
                description="Minimum clamped note duration in beats",
            ),
        ] = None,
        max_beats: Annotated[
            float | None,
            Param(
                min=0.0,
                unit="beats",
                description="Maximum clamped note duration in beats",
            ),
        ] = None,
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
        probability: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="probability",
                description="Probability of keeping each note",
            ),
        ] = 1.0,
        velocity_jitter: Annotated[
            int,
            Param(
                min=0,
                unit="velocity",
                description="Maximum symmetric random velocity offset (+/-)",
            ),
        ] = 0,
        pitch_offsets: Annotated[
            Sequence[int] | None,
            Param(
                unit="semitones",
                description="Candidate semitone offsets randomly applied to each note",
            ),
        ] = None,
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
                    None
                    if pitch_offsets is None
                    else tuple(int(o) for o in pitch_offsets)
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
        timing_beats: Annotated[
            float,
            Param(
                min=0.0,
                unit="beats",
                description="Maximum symmetric random start-time jitter (+/-)",
            ),
        ] = 0.015,
        velocity_range: Annotated[
            int,
            Param(
                min=0,
                unit="velocity",
                description="Maximum symmetric random velocity jitter (+/-)",
            ),
        ] = 8,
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
        step_beats: Annotated[
            float,
            Param(
                min=1e-4, unit="beats", description="Sub-note slice interval in beats"
            ),
        ] = 0.25,
        gate: Annotated[
            float,
            Param(
                min=0.1,
                max=1.0,
                unit="ratio",
                description="Sub-note duration fraction of each step",
            ),
        ] = 0.85,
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
        offset_beats: Annotated[
            float,
            Param(
                min=0.005,
                unit="beats",
                description="Grace note lead time before the main note in beats",
            ),
        ] = 0.04,
        grace_velocity_scale: Annotated[
            float,
            Param(
                min=0.1,
                max=1.0,
                unit="ratio",
                description="Velocity multiplier for the prepended grace note",
            ),
        ] = 0.62,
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
        key_resolver: Callable[[float], Key | None] | None = None,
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
                stage.seed
                if stage.seed is not None
                else _derive_stage_seed(base_seed, idx)
            )
            cur_notes, cur_cc, cur_bends = stage.process(
                cur_notes,
                cur_cc,
                cur_bends,
                seed=stage_seed,
                key_resolver=key_resolver,
            )
        return cur_notes, cur_cc, cur_bends

    def process_notes(
        self,
        notes: Sequence[NoteEvent],
        *,
        seed: int | None = None,
        key_resolver: Callable[[float], Key | None] | None = None,
    ) -> list[NoteEvent]:
        """Convenience wrapper returning only the transformed ``NoteEvent`` list."""
        out_notes, _, _ = self.process(notes, seed=seed, key_resolver=key_resolver)
        return out_notes

    def __call__(
        self,
        notes: Sequence[NoteEvent],
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        *,
        seed: int | None = None,
        key_resolver: Callable[[float], Key | None] | None = None,
    ) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
        return self.process(
            notes, cc_events, pitch_bends, seed=seed, key_resolver=key_resolver
        )

    # -------------------------------------------------------------- Preset serialization

    @staticmethod
    def _serialize_stage_value(value: Any, stage_name: str, key: str) -> Any:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, Key):
            return f"{value.tonic} {value.mode}"
        if isinstance(value, (list, tuple)):
            return [
                MidiFXChain._serialize_stage_value(v, stage_name, key) for v in value
            ]
        if isinstance(value, Mapping):
            return {
                str(k): MidiFXChain._serialize_stage_value(v, stage_name, key)
                for k, v in value.items()
            }
        if hasattr(value, "item") and callable(value.item):
            return value.item()
        raise ValueError(
            f"Cannot serialize parameter '{key}' of MidiFXChain stage '{stage_name}' "
            f"(unsupported type {type(value).__name__}) to JSON preset."
        )

    @staticmethod
    def _is_json_safe(value: Any) -> bool:
        if value is None or isinstance(value, (bool, int, float, str)):
            return True
        if isinstance(value, (list, tuple)):
            return all(MidiFXChain._is_json_safe(v) for v in value)
        if isinstance(value, Mapping):
            return all(
                isinstance(k, str) and MidiFXChain._is_json_safe(v)
                for k, v in value.items()
            )
        return False

    def to_preset(
        self,
        name: str = "midi_fx_chain",
        *,
        tags: list[str] | None = None,
    ) -> Preset:
        """Serialize built-in ``MidiFXChain`` stages to a lossless JSON ``Preset``."""
        from vibewhl.core.presets import Preset

        stages_data: list[dict[str, Any]] = []
        for stage in self._stages:
            stage_type = stage.method_name
            if (
                not stage._is_builtin
                or not stage_type
                or stage_type not in ALLOWED_MIDI_FX_STAGES
            ):
                raise ValueError(
                    f"Cannot serialize unregistered or custom MidiFXChain stage '{stage.name}' to Preset. "
                    "Use built-in declarative MidiFXChain stage methods."
                )
            serialized_params = {
                str(k): self._serialize_stage_value(v, stage_type, str(k))
                for k, v in stage.params.items()
            }
            stages_data.append(
                {
                    "type": stage_type,
                    "name": stage.name,
                    "enabled": bool(stage.enabled),
                    "seed": stage.seed,
                    "params": serialized_params,
                }
            )
        return Preset(
            name=name,
            kind="midi_fx_chain",
            tags=list(tags or []),
            params={
                "seed": int(self.seed),
                "stages": stages_data,
            },
        )

    @classmethod
    def from_preset(cls, preset: Preset) -> MidiFXChain:
        """Reconstruct a ``MidiFXChain`` from a ``kind='midi_fx_chain'`` ``Preset``."""
        if preset.kind != "midi_fx_chain":
            raise ValueError(
                f"MidiFXChain.from_preset() requires kind='midi_fx_chain', got '{preset.kind}'."
            )
        raw = dict(preset.params)
        chain = cls(seed=int(raw.get("seed", 0)))
        stages_raw = raw.get("stages", [])
        if not isinstance(stages_raw, list):
            raise TypeError(
                f"MidiFXChain preset '{preset.name}' field 'stages' must be a list."
            )
        for idx, entry in enumerate(stages_raw):
            if not isinstance(entry, Mapping):
                raise TypeError(
                    f"MidiFXChain preset '{preset.name}' stage {idx} must be a mapping."
                )
            stage_type = entry.get("type")
            if (
                not isinstance(stage_type, str)
                or stage_type.startswith("_")
                or stage_type not in ALLOWED_MIDI_FX_STAGES
            ):
                valid = ", ".join(sorted(ALLOWED_MIDI_FX_STAGES))
                raise ValueError(
                    f"Unknown or disallowed MidiFXChain stage '{stage_type}' in preset '{preset.name}'. "
                    f"Supported stages: {valid}"
                )
            stage_params = entry.get("params", {})
            if not isinstance(stage_params, Mapping):
                raise TypeError(
                    f"Invalid params for MidiFXChain stage '{stage_type}' in preset '{preset.name}': expected a mapping."
                )
            validated_params: dict[str, Any] = {}
            for key, value in stage_params.items():
                if not isinstance(key, str):
                    raise TypeError(
                        f"Invalid parameter name {key!r} for MidiFXChain stage '{stage_type}' in preset '{preset.name}'."
                    )
                if not cls._is_json_safe(value):
                    raise ValueError(
                        f"Non-JSON-safe parameter '{key}' for MidiFXChain stage '{stage_type}' in preset '{preset.name}'."
                    )
                validated_params[key] = value

            method = getattr(chain, stage_type)
            sig = inspect.signature(method)
            accepted = set(sig.parameters) - {"enabled", "name", "seed"}
            unknown = sorted(set(validated_params) - accepted)
            if unknown:
                raise ValueError(
                    f"Unexpected parameter(s) {unknown} for MidiFXChain stage '{stage_type}' in preset '{preset.name}'."
                )
            enabled = bool(entry.get("enabled", True))
            stage_name = entry.get("name")
            stage_seed = entry.get("seed")
            call_kwargs: dict[str, Any] = {
                **validated_params,
                "enabled": enabled,
                "name": str(stage_name) if stage_name is not None else None,
            }
            if "seed" in sig.parameters:
                call_kwargs["seed"] = None if stage_seed is None else int(stage_seed)
            try:
                method(**call_kwargs)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid parameters for MidiFXChain stage '{stage_type}' in preset '{preset.name}': {exc}"
                ) from exc
            if "seed" not in sig.parameters and stage_seed is not None:
                chain.stages[-1].set_seed(int(stage_seed))
        return chain
