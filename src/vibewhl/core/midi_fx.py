"""Fluent, non-destructive MIDI FX chain (`MidiFXChain` & `MidiFXStage`).

Pure-Python, deterministic MIDI event transformers that operate on
``(notes, cc_events, pitch_bends)`` streams without mutating input
``Pattern`` or ``NoteEvent`` instances. Attachable to both ``PatternClip.midi_fx``
(evaluated first) and ``Track.midi_fx`` (evaluated second, before
``render_instrument_notes``).
"""

from __future__ import annotations

import copy
import inspect
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np

from vibewhl.core._chain_protocol import StageChainMixin
from vibewhl.core.catalog import Param
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.pattern import Pattern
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
        "note_echo",
        "pitch_transpose",
        "note_filter",
        "cc_mapper",
        "euclidean_generator",
        "strum",
        "melody_generator",
        "chord_stacks",
        "rhythm_generator",
        "cc_modulator",
        "quantize",
        "groove",
        "mpe_expression",
        "note_adder",
        "midi_bloom",
        "midi_rain",
        "midi_stamp",
        "note_random",
        "super_midi",
        "euclid_seq",
        "step_seq",
        "arpgen",
        "bassgen",
        "cadence",
        "conductor",
        "counterpointer",
        "drift",
        "drumgen",
        "ghost",
        "harmonic_atlas",
        "lifeform",
        "markov",
        "melevolve",
        "melgen",
        "mnemosyne",
        "oracle",
        "padseq",
        "polymeter",
        "sprout",
        "worms",
        "xoxolo",
        "gater",
        "gremlin_driver",
        "ground",
        "m_mix",
        "mixgen",
        "retune",
        "sidecar",
        "t0x1c",
    }
)

ArpMode = Literal["up", "down", "up_down", "down_up", "random", "as_played"]
QuantizeDirection = Literal["nearest", "down", "up"]
OutOfRangeMode = Literal["clamp", "drop", "wrap"]
_VALID_ARP_MODES: tuple[str, ...] = (
    "up",
    "down",
    "up_down",
    "down_up",
    "random",
    "as_played",
)
_VALID_QUANTIZE_DIRECTIONS: tuple[str, ...] = ("nearest", "down", "up")
_VALID_OUT_OF_RANGE_MODES: tuple[str, ...] = ("clamp", "drop", "wrap")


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


def _sanitize_cc(cc_events: Sequence[CCEvent] | None) -> list[CCEvent]:
    """Deep-copy, clamp (controller/value 0..127, channel 0..15, beat >= 0), and sort CC events."""
    if not cc_events:
        return []
    out: list[CCEvent] = []
    for e in cc_events:
        beat = float(e.beat)
        if not math.isfinite(beat):
            continue
        out.append(
            e.model_copy(
                deep=True,
                update={
                    "controller": max(0, min(127, int(e.controller))),
                    "value": max(0, min(127, round(float(e.value)))),
                    "beat": max(0.0, beat),
                    "channel": max(0, min(15, int(e.channel))),
                },
            )
        )
    out.sort(key=lambda e: (e.beat, e.channel, e.controller, e.value))
    return out


def _sanitize_bends(
    pitch_bends: Sequence[PitchBendEvent] | None,
) -> list[PitchBendEvent]:
    """Deep-copy, clamp (channel 0..15, beat >= 0), and sort pitch bend events."""
    if not pitch_bends:
        return []
    out: list[PitchBendEvent] = []
    for e in pitch_bends:
        beat = float(e.beat)
        semitones = float(e.semitones)
        if not (math.isfinite(beat) and math.isfinite(semitones)):
            continue
        out.append(
            e.model_copy(
                deep=True,
                update={
                    "semitones": semitones,
                    "beat": max(0.0, beat),
                    "channel": max(0, min(15, int(e.channel))),
                },
            )
        )
    out.sort(key=lambda e: (e.beat, e.channel, e.semitones))
    return out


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
    """Deprecated: use ``Pattern.humanize(...)`` or ``apply_groove(...)`` instead."""
    warnings.warn(
        "humanize_notes() is deprecated; use Pattern.humanize("
        "timing_beats=..., velocity_range=..., seed=...) or apply_groove() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return (
        Pattern(notes=list(notes))
        .humanize(
            timing_beats=timing_beats,
            velocity_range=velocity_range,
            seed=seed,
        )
        .notes
    )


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


from vibewhl.core.errors import validate_finite_float as _validate_finite_float


def _validate_int_param(
    name: str,
    value: Any,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeValidationError(f"{name} must be an integer, got {value!r}")
    ival = int(value)
    if min_value is not None and ival < min_value:
        raise ParameterValidationError(f"{name} must be >= {min_value}, got {value!r}")
    if max_value is not None and ival > max_value:
        raise ParameterValidationError(f"{name} must be <= {max_value}, got {value!r}")
    return ival


_ValidationErrorList = list[tuple[str, str, str]]


def _check_float(
    errors: _ValidationErrorList,
    name: str,
    value: Any,
    hint: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float | None:
    try:
        return _validate_finite_float(
            name,
            value,
            min_value=min_value,
            max_value=max_value,
            strictly_positive=strictly_positive,
        )
    except (ValueError, TypeError) as exc:
        errors.append((name, str(exc), hint))
        return None


def _check_int(
    errors: _ValidationErrorList,
    name: str,
    value: Any,
    hint: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int | None:
    try:
        return _validate_int_param(
            name, value, min_value=min_value, max_value=max_value
        )
    except (ValueError, TypeError) as exc:
        errors.append((name, str(exc), hint))
        return None


def _check_bool(
    errors: _ValidationErrorList,
    name: str,
    value: Any,
    *,
    prefix: str = "",
) -> None:
    if not isinstance(value, bool):
        errors.append(
            (
                name,
                f"{prefix}{name} must be bool, got {type(value).__name__}",
                f"Pass {name}=True or False.",
            )
        )


def _check_choice(
    errors: _ValidationErrorList,
    name: str,
    value: Any,
    valid_choices: Sequence[str],
    label: str,
) -> None:
    if value not in valid_choices:
        valid = ", ".join(valid_choices)
        errors.append(
            (
                name,
                f"Unknown {label} {value!r}. Valid: {valid}",
                f"Use one of: {valid}.",
            )
        )


def _check_resolver(
    errors: _ValidationErrorList,
    param_name: str,
    fn: Callable[[], Any],
    hint: str,
    *,
    catch: tuple[type[Exception], ...] = (ValueError, TypeError),
) -> None:
    try:
        fn()
    except catch as exc:
        errors.append((param_name, str(exc), hint))


def _check_int_order(
    errors: _ValidationErrorList,
    lo_name: str,
    lo_val: Any,
    hi_name: str,
    hi_val: Any,
) -> None:
    if (
        isinstance(lo_val, (int, np.integer))
        and not isinstance(lo_val, bool)
        and isinstance(hi_val, (int, np.integer))
        and not isinstance(hi_val, bool)
        and int(lo_val) > int(hi_val)
    ):
        errors.append(
            (
                lo_name,
                f"{lo_name} ({lo_val}) must be <= {hi_name} ({hi_val}).",
                f"Ensure {lo_name} <= {hi_name}.",
            )
        )


def _check_cast_float_pos(
    errors: _ValidationErrorList,
    name: str,
    value: Any,
    *,
    allow_zero: bool = False,
    check_finite: bool = False,
) -> None:
    fval = float(value)
    bad = (fval < 0.0) if allow_zero else (fval <= 0.0)
    if check_finite:
        bad = bad or not math.isfinite(fval)
    if bad:
        op = ">=" if allow_zero else ">"
        errors.append(
            (name, f"{name} must be {op} 0, got {value}", f"Pass {name} {op} 0.")
        )


def _check_cast_float_range(
    errors: _ValidationErrorList,
    name: str,
    value: Any,
    lo: float,
    hi: float,
    *,
    range_label: str | None = None,
    hint: str | None = None,
) -> None:
    if not (lo <= float(value) <= hi):
        lbl = range_label if range_label is not None else f"{lo}..{hi}"
        errors.append(
            (
                name,
                f"{name} must be in {lbl}, got {value}",
                hint if hint is not None else f"Pass {name} in {lbl}.",
            )
        )


def _check_cast_int_min(
    errors: _ValidationErrorList,
    name: str,
    value: Any,
    min_val: int,
) -> None:
    if int(value) < min_val:
        errors.append(
            (
                name,
                f"{name} must be >= {min_val}, got {value}",
                f"Pass {name} >= {min_val}.",
            )
        )


def _check_cast_int_range(
    errors: _ValidationErrorList,
    name: str,
    value: Any,
    lo: int,
    hi: int,
) -> None:
    if not (lo <= int(value) <= hi):
        errors.append(
            (
                name,
                f"{name} must be in {lo}..{hi}, got {value}",
                f"Pass {name} in {lo}..{hi}.",
            )
        )


def _validate_scale_quantizer_params(
    *,
    key: Any = "C",
    mode: Any = "major",
    direction: Any = "nearest",
    follow_key_map: Any = False,
) -> _ValidationErrorList:
    """Return list of (param_name, message, hint) errors for scale_quantizer."""
    errors: _ValidationErrorList = []
    _check_bool(errors, "follow_key_map", follow_key_map, prefix="scale_quantizer ")
    _check_choice(
        errors,
        "direction",
        direction,
        _VALID_QUANTIZE_DIRECTIONS,
        "scale_quantizer direction",
    )
    _check_resolver(
        errors,
        "key",
        lambda: _resolve_key(key, mode),
        "Pass a valid Key or root note string (e.g. 'C', 'F#') with a valid scale mode (e.g. 'major', 'minor').",
    )
    return errors


def _validate_chord_generator_params(
    *,
    intervals: Any = None,
    quality: Any = None,
    velocity_scale: Any = 1.0,
    strum_beats: Any = 0.0,
) -> _ValidationErrorList:
    """Return list of (param_name, message, hint) errors for chord_generator."""
    errors: _ValidationErrorList = []
    if intervals is not None and isinstance(intervals, (str, bytes)):
        errors.append(
            (
                "intervals",
                f"intervals must be a sequence of integers or None, got {type(intervals).__name__}.",
                "Pass a tuple/list of semitone offsets such as (0, 4, 7).",
            )
        )
    else:
        valid = ", ".join(sorted(k for k in CHORD_INTERVALS if k))
        _check_resolver(
            errors,
            "intervals" if intervals is not None else "quality",
            lambda: _resolve_chord_intervals(intervals, quality),
            f"Use intervals=(0, 4, 7) or a valid chord quality: {valid}.",
        )
    _check_float(
        errors,
        "velocity_scale",
        velocity_scale,
        "Set velocity_scale to a finite float >= 0.0.",
        min_value=0.0,
    )
    _check_float(
        errors,
        "strum_beats",
        strum_beats,
        "Set strum_beats to a finite float >= 0.0.",
        min_value=0.0,
    )
    return errors


def _validate_arpeggiator_params(
    *,
    rate_beats: Any = 0.25,
    mode: Any = "up",
    octaves: Any = 1,
    gate: Any = 0.85,
    chord_window_beats: Any = 0.05,
) -> _ValidationErrorList:
    """Return list of (param_name, message, hint) errors for arpeggiator."""
    errors: _ValidationErrorList = []
    _check_choice(errors, "mode", mode, _VALID_ARP_MODES, "arpeggiator mode")
    _check_float(
        errors,
        "rate_beats",
        rate_beats,
        "Set rate_beats to a positive finite float (e.g. 0.25).",
        strictly_positive=True,
    )
    _check_int(
        errors, "octaves", octaves, "Set octaves to an integer >= 1.", min_value=1
    )
    _check_float(
        errors,
        "gate",
        gate,
        "Set gate to a finite float in (0.0, 1.0].",
        strictly_positive=True,
    )
    _check_float(
        errors,
        "chord_window_beats",
        chord_window_beats,
        "Set chord_window_beats to a finite float >= 0.0.",
        min_value=0.0,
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
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    _check_float(errors, "scale", scale, "Set scale to a finite float.")
    _check_int(errors, "offset", offset, "Set offset to an integer.")
    _check_int(
        errors,
        "min_velocity",
        min_velocity,
        "Set min_velocity to an integer in 1..127.",
        min_value=1,
        max_value=127,
    )
    _check_int(
        errors,
        "max_velocity",
        max_velocity,
        "Set max_velocity to an integer in 1..127.",
        min_value=1,
        max_value=127,
    )
    _check_float(
        errors,
        "curve",
        curve,
        "Set curve to a positive finite float (e.g. 1.0).",
        strictly_positive=True,
    )
    if fixed is not None:
        _check_int(
            errors,
            "fixed",
            fixed,
            "Set fixed to an integer in 1..127 or None.",
            min_value=1,
            max_value=127,
        )
    return errors


def _validate_note_length_params(
    *,
    scale: Any = 1.0,
    fixed_beats: Any = None,
    add_beats: Any = 0.0,
    min_beats: Any = None,
    max_beats: Any = None,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    for pname, val in (("scale", scale), ("add_beats", add_beats)):
        _check_float(errors, pname, val, f"Set {pname} to a finite float.")
    for pname, val in (
        ("fixed_beats", fixed_beats),
        ("min_beats", min_beats),
        ("max_beats", max_beats),
    ):
        if val is not None:
            _check_float(errors, pname, val, f"Set {pname} to a finite float or None.")
    return errors


def _validate_random_probability_params(
    *,
    probability: Any = 1.0,
    velocity_jitter: Any = 0,
    pitch_offsets: Any = None,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    _check_float(
        errors,
        "probability",
        probability,
        "Set probability to a finite float in [0.0, 1.0].",
        min_value=0.0,
        max_value=1.0,
    )
    _check_int(
        errors,
        "velocity_jitter",
        velocity_jitter,
        "Set velocity_jitter to an integer >= 0.",
        min_value=0,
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
                if (
                    _check_int(
                        errors,
                        "pitch_offsets",
                        item,
                        "Ensure all entries in pitch_offsets are integers.",
                    )
                    is None
                ):
                    break
    return errors


def _validate_humanizer_params(
    *,
    timing_beats: Any = 0.015,
    velocity_range: Any = 8,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    _check_float(
        errors,
        "timing_beats",
        timing_beats,
        "Set timing_beats to a finite float >= 0.0.",
        min_value=0.0,
    )
    _check_int(
        errors,
        "velocity_range",
        velocity_range,
        "Set velocity_range to an integer >= 0.",
        min_value=0,
    )
    return errors


def _validate_note_chop_params(
    *,
    step_beats: Any = 0.25,
    gate: Any = 0.85,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    _check_float(
        errors,
        "step_beats",
        step_beats,
        "Set step_beats to a positive finite float.",
        strictly_positive=True,
    )
    _check_float(
        errors,
        "gate",
        gate,
        "Set gate to a positive finite float in (0.0, 1.0].",
        strictly_positive=True,
    )
    return errors


def _validate_note_flam_params(
    *,
    offset_beats: Any = 0.04,
    grace_velocity_scale: Any = 0.62,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    _check_float(
        errors,
        "offset_beats",
        offset_beats,
        "Set offset_beats to a positive finite float.",
        strictly_positive=True,
    )
    _check_float(
        errors,
        "grace_velocity_scale",
        grace_velocity_scale,
        "Set grace_velocity_scale to a positive finite float in (0.0, 1.0].",
        strictly_positive=True,
    )
    return errors


def _validate_note_echo_params(
    *,
    delay_beats: Any = 0.5,
    repeats: Any = 3,
    velocity_decay: Any = 0.7,
    pitch_step: Any = 0,
    include_original: Any = True,
    min_velocity: Any = 1,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    _check_float(
        errors,
        "delay_beats",
        delay_beats,
        "Set delay_beats to a positive finite float.",
        strictly_positive=True,
    )
    _check_int(
        errors,
        "repeats",
        repeats,
        "Set repeats to an integer in 1..64.",
        min_value=1,
        max_value=64,
    )
    _check_float(
        errors,
        "velocity_decay",
        velocity_decay,
        "Set velocity_decay to a finite float in [0.0, 1.0].",
        min_value=0.0,
        max_value=1.0,
    )
    _check_int(
        errors,
        "pitch_step",
        pitch_step,
        "Set pitch_step to an integer in -48..48.",
        min_value=-48,
        max_value=48,
    )
    _check_bool(errors, "include_original", include_original)
    _check_int(
        errors,
        "min_velocity",
        min_velocity,
        "Set min_velocity to an integer in 1..127.",
        min_value=1,
        max_value=127,
    )
    return errors


def _validate_pitch_transpose_params(
    *,
    semitones: Any = 0,
    octaves: Any = 0,
    min_pitch: Any = 0,
    max_pitch: Any = 127,
    out_of_range: Any = "clamp",
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    _check_int(
        errors,
        "semitones",
        semitones,
        "Set semitones to an integer in -127..127.",
        min_value=-127,
        max_value=127,
    )
    _check_int(
        errors,
        "octaves",
        octaves,
        "Set octaves to an integer in -10..10.",
        min_value=-10,
        max_value=10,
    )
    lo = _check_int(
        errors,
        "min_pitch",
        min_pitch,
        "Set min_pitch to an integer in 0..127.",
        min_value=0,
        max_value=127,
    )
    hi = _check_int(
        errors,
        "max_pitch",
        max_pitch,
        "Set max_pitch to an integer in 0..127.",
        min_value=0,
        max_value=127,
    )
    if lo is not None and hi is not None and lo > hi:
        errors.append(
            (
                "min_pitch",
                f"min_pitch ({lo}) must be <= max_pitch ({hi}).",
                "Ensure min_pitch <= max_pitch.",
            )
        )
    _check_choice(
        errors,
        "out_of_range",
        out_of_range,
        _VALID_OUT_OF_RANGE_MODES,
        "out_of_range mode",
    )
    return errors


def _validate_note_filter_params(
    *,
    min_pitch: Any = 0,
    max_pitch: Any = 127,
    min_velocity: Any = 1,
    max_velocity: Any = 127,
    channels: Any = None,
    invert: Any = False,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    for pname, val, lo_b, hi_b in (
        ("min_pitch", min_pitch, 0, 127),
        ("max_pitch", max_pitch, 0, 127),
        ("min_velocity", min_velocity, 1, 127),
        ("max_velocity", max_velocity, 1, 127),
    ):
        _check_int(
            errors,
            pname,
            val,
            f"Set {pname} to an integer in {lo_b}..{hi_b}.",
            min_value=lo_b,
            max_value=hi_b,
        )
    _check_int_order(errors, "min_pitch", min_pitch, "max_pitch", max_pitch)
    _check_int_order(errors, "min_velocity", min_velocity, "max_velocity", max_velocity)
    if channels is not None:
        if isinstance(channels, (str, bytes)) or not isinstance(channels, Sequence):
            errors.append(
                (
                    "channels",
                    f"channels must be a sequence of MIDI channels (0..15) or None, got {type(channels).__name__}.",
                    "Pass a tuple/list of ints in 0..15 or None.",
                )
            )
        else:
            for ch in channels:
                if (
                    _check_int(
                        errors,
                        "channels",
                        ch,
                        "Ensure all channel entries are integers in 0..15.",
                        min_value=0,
                        max_value=15,
                    )
                    is None
                ):
                    break
    _check_bool(errors, "invert", invert)
    return errors


def _validate_cc_mapper_params(
    *,
    source_cc: Any = 1,
    target_cc: Any = 1,
    scale: Any = 1.0,
    offset: Any = 0,
    min_value: Any = 0,
    max_value: Any = 127,
    invert: Any = False,
    curve: Any = 1.0,
    keep_source: Any = False,
    channel: Any = None,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    for pname, val in (
        ("source_cc", source_cc),
        ("target_cc", target_cc),
        ("min_value", min_value),
        ("max_value", max_value),
    ):
        _check_int(
            errors,
            pname,
            val,
            f"Set {pname} to an integer in 0..127.",
            min_value=0,
            max_value=127,
        )
    _check_int_order(errors, "min_value", min_value, "max_value", max_value)
    _check_float(errors, "scale", scale, "Set scale to a finite float.")
    _check_int(
        errors,
        "offset",
        offset,
        "Set offset to an integer in -127..127.",
        min_value=-127,
        max_value=127,
    )
    _check_float(
        errors,
        "curve",
        curve,
        "Set curve to a positive finite float.",
        strictly_positive=True,
    )
    _check_bool(errors, "invert", invert)
    _check_bool(errors, "keep_source", keep_source)
    if channel is not None:
        _check_int(
            errors,
            "channel",
            channel,
            "Set channel to an integer in 0..15 or None.",
            min_value=0,
            max_value=15,
        )
    return errors


def _validate_euclidean_generator_params(
    *,
    pulses: Any = 4,
    steps: Any = 16,
    rotation: Any = 0,
    step_beats: Any = 0.25,
    pitch: Any = 36,
    velocity: Any = 100,
    gate: Any = 0.8,
    bars: Any = 1.0,
    beats_per_bar: Any = 4.0,
    channel: Any = 0,
    merge: Any = False,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    s_val = _check_int(
        errors,
        "steps",
        steps,
        "Set steps to an integer in 1..256.",
        min_value=1,
        max_value=256,
    )
    p_val = _check_int(
        errors,
        "pulses",
        pulses,
        "Set pulses to an integer >= 0.",
        min_value=0,
        max_value=256,
    )
    if p_val is not None and s_val is not None and p_val > s_val:
        errors.append(
            (
                "pulses",
                f"pulses ({p_val}) must be <= steps ({s_val}).",
                "Ensure 0 <= pulses <= steps.",
            )
        )
    _check_int(errors, "rotation", rotation, "Set rotation to an integer.")
    _check_float(
        errors,
        "step_beats",
        step_beats,
        "Set step_beats to a positive finite float.",
        strictly_positive=True,
    )
    _check_int(
        errors,
        "pitch",
        pitch,
        "Set pitch to an integer in 0..127.",
        min_value=0,
        max_value=127,
    )
    _check_int(
        errors,
        "velocity",
        velocity,
        "Set velocity to an integer in 1..127.",
        min_value=1,
        max_value=127,
    )
    _check_float(
        errors,
        "gate",
        gate,
        "Set gate to a finite float in (0.0, 1.0].",
        strictly_positive=True,
        max_value=1.0,
    )
    _check_float(
        errors,
        "bars",
        bars,
        "Set bars to a positive finite float.",
        strictly_positive=True,
    )
    _check_float(
        errors,
        "beats_per_bar",
        beats_per_bar,
        "Set beats_per_bar to a positive finite float.",
        strictly_positive=True,
    )
    _check_int(
        errors,
        "channel",
        channel,
        "Set channel to an integer in 0..15.",
        min_value=0,
        max_value=15,
    )
    _check_bool(errors, "merge", merge)
    return errors


def _validate_strum_params(
    *,
    spread_beats: float = 0.06,
    direction: str = "down",
    velocity_ramp: float = -0.08,
    chord_window_beats: float = 0.02,
    preserve_end: bool = True,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    _check_cast_float_pos(
        errors, "spread_beats", spread_beats, allow_zero=True, check_finite=True
    )
    if str(direction).strip().lower() not in ("down", "up", "alternate", "random"):
        errors.append(
            (
                "direction",
                f"direction must be one of down, up, alternate, random; got {direction!r}",
                "Use a valid strum direction.",
            )
        )
    _check_cast_float_pos(
        errors,
        "chord_window_beats",
        chord_window_beats,
        allow_zero=True,
        check_finite=True,
    )
    del velocity_ramp, preserve_end
    return errors


def _validate_melody_generator_params(
    *,
    key: Key | str = "C",
    mode: str = "minor",
    bars: float = 2.0,
    beats_per_bar: float = 4.0,
    step_beats: float = 0.5,
    density: float = 0.7,
    low_pitch: int = 60,
    high_pitch: int = 79,
    max_leap: int = 5,
    velocity: int = 96,
    gate: float = 0.85,
    channel: int = 0,
    merge: bool = False,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    _check_resolver(
        errors,
        "key",
        lambda: _resolve_key(key, mode),
        "Provide a valid musical key and mode.",
        catch=(ValueError, TypeError, KeyError),
    )
    _check_cast_float_pos(errors, "bars", bars)
    _check_cast_float_pos(errors, "beats_per_bar", beats_per_bar)
    _check_cast_float_pos(errors, "step_beats", step_beats)
    _check_cast_float_range(
        errors,
        "density",
        density,
        0.0,
        1.0,
        range_label="0..1",
        hint="Pass density between 0.0 and 1.0.",
    )
    if not (0 <= int(low_pitch) <= int(high_pitch) <= 127):
        errors.append(
            (
                "low_pitch",
                f"pitch range invalid: {low_pitch}..{high_pitch}",
                "Ensure 0 <= low_pitch <= high_pitch <= 127.",
            )
        )
    _check_cast_int_min(errors, "max_leap", max_leap, 1)
    _check_cast_int_range(errors, "velocity", velocity, 1, 127)
    _check_cast_float_range(errors, "gate", gate, 0.05, 1.0)
    _check_cast_int_range(errors, "channel", channel, 0, 15)
    del merge
    return errors


def _validate_chord_stacks_params(
    *,
    intervals: Sequence[int] | None = None,
    scale_degrees: Sequence[int] | None = None,
    key: Key | str = "C",
    mode: str = "major",
    spread_octaves: int = 0,
    drop_voicing: int = 0,
    velocity_scale: float = 0.9,
    include_root: bool = True,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    if scale_degrees is not None:
        _check_resolver(
            errors,
            "key",
            lambda: _resolve_key(key, mode),
            "Provide a valid key and mode for diatonic stacking.",
            catch=(ValueError, TypeError, KeyError),
        )
    if int(drop_voicing) not in (0, 2, 3):
        errors.append(
            (
                "drop_voicing",
                f"drop_voicing must be 0, 2, or 3; got {drop_voicing}",
                "Use 0, 2, or 3.",
            )
        )
    _check_cast_float_pos(errors, "velocity_scale", velocity_scale)
    del intervals, spread_octaves, include_root
    return errors


def _validate_rhythm_generator_params(
    *,
    pattern: Sequence[int | float] | str | None = None,
    steps: int = 16,
    pulses: int = 5,
    step_beats: float = 0.25,
    bars: float = 1.0,
    beats_per_bar: float = 4.0,
    pitch: int = 36,
    velocity: int = 100,
    accent_velocity: int = 120,
    gate: float = 0.8,
    density: float = 1.0,
    channel: int = 0,
    merge: bool = False,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    _check_cast_int_min(errors, "steps", steps, 1)
    _check_cast_int_min(errors, "pulses", pulses, 0)
    _check_cast_float_pos(errors, "step_beats", step_beats)
    _check_cast_float_pos(errors, "bars", bars)
    _check_cast_float_range(errors, "density", density, 0.0, 1.0, range_label="0..1")
    _check_cast_int_range(errors, "pitch", pitch, 0, 127)
    _check_cast_int_range(errors, "velocity", velocity, 1, 127)
    _check_cast_int_range(errors, "accent_velocity", accent_velocity, 1, 127)
    _check_cast_float_range(errors, "gate", gate, 0.05, 1.0)
    _check_cast_int_range(errors, "channel", channel, 0, 15)
    del pattern, beats_per_bar, merge
    return errors


def _validate_cc_modulator_params(
    *,
    controller: int = 1,
    waveform: str = "sine",
    rate_beats: float = 4.0,
    min_value: int = 0,
    max_value: int = 127,
    step_beats: float = 0.25,
    start_beat: float = 0.0,
    end_beat: float | None = None,
    phase: float = 0.0,
    channel: int = 0,
    emit_pitch_bend: bool = False,
    semitone_range: float = 2.0,
    merge: bool = True,
) -> _ValidationErrorList:
    errors: _ValidationErrorList = []
    _check_cast_int_range(errors, "controller", controller, 0, 127)
    if str(waveform).strip().lower() not in ("sine", "tri", "saw", "square", "sh"):
        errors.append(
            (
                "waveform",
                f"waveform must be sine/tri/saw/square/sh, got {waveform!r}",
                "Use a valid LFO waveform.",
            )
        )
    _check_cast_float_pos(errors, "rate_beats", rate_beats)
    _check_cast_float_pos(errors, "step_beats", step_beats)
    if not (0 <= int(min_value) <= 127 and 0 <= int(max_value) <= 127):
        errors.append(
            (
                "min_value",
                "min_value and max_value must be in 0..127",
                "Pass values in 0..127.",
            )
        )
    _check_cast_int_range(errors, "channel", channel, 0, 15)
    del start_beat, end_beat, phase, emit_pitch_bend, semitone_range, merge
    return errors


_BUILTIN_MIDI_FX_VALIDATORS: dict[str, Callable[..., _ValidationErrorList]] = {
    "arpeggiator": _validate_arpeggiator_params,
    "chord_generator": _validate_chord_generator_params,
    "scale_quantizer": _validate_scale_quantizer_params,
    "velocity_processor": _validate_velocity_processor_params,
    "note_length": _validate_note_length_params,
    "random_probability": _validate_random_probability_params,
    "humanizer": _validate_humanizer_params,
    "note_chop": _validate_note_chop_params,
    "note_flam": _validate_note_flam_params,
    "note_echo": _validate_note_echo_params,
    "pitch_transpose": _validate_pitch_transpose_params,
    "note_filter": _validate_note_filter_params,
    "cc_mapper": _validate_cc_mapper_params,
    "euclidean_generator": _validate_euclidean_generator_params,
    "strum": _validate_strum_params,
    "melody_generator": _validate_melody_generator_params,
    "chord_stacks": _validate_chord_stacks_params,
    "rhythm_generator": _validate_rhythm_generator_params,
    "cc_modulator": _validate_cc_modulator_params,
}


def _raise_if_invalid(stage_name: str, **params: Any) -> None:
    """Validate built-in stage parameters and raise ParameterValidationError on first failure."""
    errs = _BUILTIN_MIDI_FX_VALIDATORS[stage_name](**params)
    if errs:
        raise ParameterValidationError(errs[0][1])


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
    _raise_if_invalid(
        "scale_quantizer",
        key=key,
        mode=mode,
        direction=direction,
        follow_key_map=follow_key_map,
    )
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
        raise ParameterValidationError(
            f"Unknown chord quality {quality!r}. Available: {valid}"
        )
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
    _raise_if_invalid(
        "arpeggiator",
        rate_beats=rate_beats,
        mode=mode,
        octaves=octaves,
        gate=gate,
        chord_window_beats=chord_window_beats,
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
    return (
        Pattern(notes=list(notes))
        .humanize(
            timing_beats=float(timing_beats),
            velocity_range=int(velocity_range),
            seed=int(seed),
        )
        .notes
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


def _apply_note_echo(
    notes: list[NoteEvent],
    *,
    delay_beats: float = 0.5,
    repeats: int = 3,
    velocity_decay: float = 0.7,
    pitch_step: int = 0,
    include_original: bool = True,
    min_velocity: int = 1,
    seed: int = 0,
) -> list[NoteEvent]:
    del seed
    _raise_if_invalid(
        "note_echo",
        delay_beats=delay_beats,
        repeats=repeats,
        velocity_decay=velocity_decay,
        pitch_step=pitch_step,
        include_original=include_original,
        min_velocity=min_velocity,
    )
    delay = float(delay_beats)
    n_rep = int(repeats)
    decay = float(velocity_decay)
    p_step = int(pitch_step)
    min_vel = int(min_velocity)
    out: list[NoteEvent] = []
    for n in notes:
        if include_original:
            out.append(n.model_copy(deep=True))
        for k in range(1, n_rep + 1):
            vel = round(float(n.velocity) * (decay**k))
            if vel < min_vel:
                break
            out.append(
                n.model_copy(
                    deep=True,
                    update={
                        "start_beat": max(0.0, float(n.start_beat) + k * delay),
                        "pitch": _clamp_pitch(n.pitch + k * p_step),
                        "velocity": _clamp_velocity(vel),
                    },
                )
            )
    return out


def _apply_pitch_transpose(
    notes: list[NoteEvent],
    *,
    semitones: int = 0,
    octaves: int = 0,
    min_pitch: int = 0,
    max_pitch: int = 127,
    out_of_range: OutOfRangeMode = "clamp",
    seed: int = 0,
) -> list[NoteEvent]:
    del seed
    _raise_if_invalid(
        "pitch_transpose",
        semitones=semitones,
        octaves=octaves,
        min_pitch=min_pitch,
        max_pitch=max_pitch,
        out_of_range=out_of_range,
    )
    shift = int(semitones) + 12 * int(octaves)
    lo = int(min_pitch)
    hi = int(max_pitch)
    out: list[NoteEvent] = []
    for n in notes:
        p = int(n.pitch) + shift
        if out_of_range == "drop":
            if not (lo <= p <= hi):
                continue
        elif out_of_range == "wrap":
            if hi - lo >= 12:
                while p < lo:
                    p += 12
                while p > hi:
                    p -= 12
            p = max(lo, min(hi, p))
        else:
            p = max(lo, min(hi, p))
        out.append(n.model_copy(deep=True, update={"pitch": _clamp_pitch(p)}))
    return out


def _apply_note_filter(
    notes: list[NoteEvent],
    *,
    min_pitch: int = 0,
    max_pitch: int = 127,
    min_velocity: int = 1,
    max_velocity: int = 127,
    channels: Sequence[int] | None = None,
    invert: bool = False,
    seed: int = 0,
) -> list[NoteEvent]:
    del seed
    _raise_if_invalid(
        "note_filter",
        min_pitch=min_pitch,
        max_pitch=max_pitch,
        min_velocity=min_velocity,
        max_velocity=max_velocity,
        channels=channels,
        invert=invert,
    )
    lo_p, hi_p = int(min_pitch), int(max_pitch)
    lo_v, hi_v = int(min_velocity), int(max_velocity)
    ch_set = None if channels is None else {int(c) for c in channels}
    out: list[NoteEvent] = []
    for n in notes:
        matches = (
            lo_p <= n.pitch <= hi_p
            and lo_v <= n.velocity <= hi_v
            and (ch_set is None or n.channel in ch_set)
        )
        if invert:
            matches = not matches
        if matches:
            out.append(n.model_copy(deep=True))
    return out


def _apply_cc_mapper(
    notes: list[NoteEvent],
    cc_events: list[CCEvent],
    pitch_bends: list[PitchBendEvent],
    *,
    source_cc: int = 1,
    target_cc: int = 1,
    scale: float = 1.0,
    offset: int = 0,
    min_value: int = 0,
    max_value: int = 127,
    invert: bool = False,
    curve: float = 1.0,
    keep_source: bool = False,
    channel: int | None = None,
    seed: int = 0,
) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
    del seed
    _raise_if_invalid(
        "cc_mapper",
        source_cc=source_cc,
        target_cc=target_cc,
        scale=scale,
        offset=offset,
        min_value=min_value,
        max_value=max_value,
        invert=invert,
        curve=curve,
        keep_source=keep_source,
        channel=channel,
    )
    src_cc = int(source_cc)
    dst_cc = int(target_cc)
    sc = float(scale)
    off = int(offset)
    lo = int(min_value)
    hi = int(max_value)
    cv = float(curve)
    ch_filter = None if channel is None else int(channel)

    out_cc: list[CCEvent] = []
    for e in cc_events:
        if e.controller == src_cc and (ch_filter is None or e.channel == ch_filter):
            if keep_source and dst_cc != src_cc:
                out_cc.append(e.model_copy(deep=True))
            norm = max(0.0, min(1.0, float(e.value) / 127.0))
            if invert:
                norm = 1.0 - norm
            shaped = (norm**cv) * 127.0
            mapped_val = max(lo, min(hi, round(shaped * sc + off)))
            out_cc.append(
                e.model_copy(
                    deep=True,
                    update={
                        "controller": dst_cc,
                        "value": max(0, min(127, int(mapped_val))),
                    },
                )
            )
        else:
            out_cc.append(e.model_copy(deep=True))
    return notes, out_cc, pitch_bends


def _bjorklund_pattern(pulses: int, steps: int, rotation: int = 0) -> list[bool]:
    """Compute a deterministic Euclidean rhythm bitmask of length ``steps``."""
    if steps <= 0:
        return []
    if pulses <= 0:
        return [False] * steps
    if pulses >= steps:
        return [True] * steps
    # Bresenham / Bjorklund evenly-spaced pulse distribution
    pattern = [((i * pulses) % steps) < pulses for i in range(steps)]
    rot = int(rotation) % steps
    if rot:
        pattern = pattern[-rot:] + pattern[:-rot]
    return pattern


def _apply_euclidean_generator(
    notes: list[NoteEvent],
    *,
    pulses: int = 4,
    steps: int = 16,
    rotation: int = 0,
    step_beats: float = 0.25,
    pitch: int = 36,
    velocity: int = 100,
    gate: float = 0.8,
    bars: float = 1.0,
    beats_per_bar: float = 4.0,
    channel: int = 0,
    merge: bool = False,
    seed: int = 0,
) -> list[NoteEvent]:
    del seed
    _raise_if_invalid(
        "euclidean_generator",
        pulses=pulses,
        steps=steps,
        rotation=rotation,
        step_beats=step_beats,
        pitch=pitch,
        velocity=velocity,
        gate=gate,
        bars=bars,
        beats_per_bar=beats_per_bar,
        channel=channel,
        merge=merge,
    )
    mask = _bjorklund_pattern(int(pulses), int(steps), int(rotation))
    step_len = float(step_beats)
    dur = step_len * float(gate)
    total_beats = float(bars) * float(beats_per_bar)
    p = _clamp_pitch(pitch)
    v = _clamp_velocity(velocity)
    ch = max(0, min(15, int(channel)))

    generated: list[NoteEvent] = []
    idx = 0
    t = 0.0
    while t < total_beats - 1e-9:
        if mask[idx % len(mask)]:
            note_dur = min(dur, total_beats - t)
            if note_dur > 1e-9:
                generated.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=t,
                        duration_beats=note_dur,
                        velocity=v,
                        channel=ch,
                    )
                )
        idx += 1
        t = idx * step_len

    if merge:
        return [n.model_copy(deep=True) for n in notes] + generated
    return generated


def _apply_strum(
    notes: list[NoteEvent],
    *,
    spread_beats: float = 0.06,
    direction: str = "down",
    velocity_ramp: float = -0.08,
    chord_window_beats: float = 0.02,
    preserve_end: bool = True,
    seed: int = 0,
) -> list[NoteEvent]:
    _raise_if_invalid(
        "strum",
        spread_beats=spread_beats,
        direction=direction,
        velocity_ramp=velocity_ramp,
        chord_window_beats=chord_window_beats,
        preserve_end=preserve_end,
    )
    if not notes:
        return []
    ordered = sorted(notes, key=lambda e: (e.start_beat, e.pitch))
    groups: list[list[NoteEvent]] = []
    for n in ordered:
        if not groups or (
            float(n.start_beat) - float(groups[-1][0].start_beat)
        ) > float(chord_window_beats):
            groups.append([n])
        else:
            groups[-1].append(n)

    rng = np.random.default_rng(seed)
    dir_key = str(direction).strip().lower()
    out: list[NoteEvent] = []
    for g_idx, grp in enumerate(groups):
        if len(grp) <= 1 or spread_beats <= 0.0:
            out.extend(n.model_copy(deep=True) for n in grp)
            continue
        if dir_key == "down":
            seq = sorted(grp, key=lambda e: e.pitch)
        elif dir_key == "up":
            seq = sorted(grp, key=lambda e: e.pitch, reverse=True)
        elif dir_key == "alternate":
            seq = sorted(grp, key=lambda e: e.pitch, reverse=(g_idx % 2 == 1))
        else:
            seq = list(grp)
            rng.shuffle(seq)
        step = float(spread_beats) / max(1, len(seq) - 1)
        for i, n in enumerate(seq):
            dt = i * step
            frac = i / max(1, len(seq) - 1)
            vel = _clamp_velocity(n.velocity * (1.0 + float(velocity_ramp) * frac))
            new_dur = (
                max(0.02, float(n.duration_beats) - dt)
                if preserve_end
                else float(n.duration_beats)
            )
            out.append(
                n.model_copy(
                    deep=True,
                    update={
                        "start_beat": float(n.start_beat) + dt,
                        "duration_beats": new_dur,
                        "velocity": vel,
                    },
                )
            )
    return _sanitize_notes(out)


def _apply_melody_generator(
    notes: list[NoteEvent],
    *,
    key: Key | str = "C",
    mode: str = "minor",
    bars: float = 2.0,
    beats_per_bar: float = 4.0,
    step_beats: float = 0.5,
    density: float = 0.7,
    low_pitch: int = 60,
    high_pitch: int = 79,
    max_leap: int = 5,
    velocity: int = 96,
    gate: float = 0.85,
    channel: int = 0,
    merge: bool = False,
    seed: int = 0,
) -> list[NoteEvent]:
    _raise_if_invalid(
        "melody_generator",
        key=key,
        mode=mode,
        bars=bars,
        beats_per_bar=beats_per_bar,
        step_beats=step_beats,
        density=density,
        low_pitch=low_pitch,
        high_pitch=high_pitch,
        max_leap=max_leap,
        velocity=velocity,
        gate=gate,
        channel=channel,
        merge=merge,
    )
    resolved_key = _resolve_key(key, mode)
    pcs = set(resolved_key.pitch_classes)
    scale_pitches = [
        p for p in range(int(low_pitch), int(high_pitch) + 1) if (p % 12) in pcs
    ]
    if not scale_pitches:
        scale_pitches = [int(low_pitch)]

    rng = np.random.default_rng(seed)
    total_beats = float(bars) * float(beats_per_bar)
    step_len = float(step_beats)
    dur = step_len * float(gate)
    ch = max(0, min(15, int(channel)))
    cur_idx = len(scale_pitches) // 2
    generated: list[NoteEvent] = []
    t = 0.0
    step_i = 0
    while t < total_beats - 1e-9:
        if float(rng.random()) <= float(density):
            leap = int(rng.integers(-int(max_leap), int(max_leap) + 1))
            cur_idx = max(0, min(len(scale_pitches) - 1, cur_idx + leap))
            vel_jit = int(rng.integers(-8, 9))
            vel = _clamp_velocity(int(velocity) + vel_jit)
            note_dur = min(dur, total_beats - t)
            if note_dur > 1e-6:
                generated.append(
                    NoteEvent(
                        pitch=scale_pitches[cur_idx],
                        start_beat=t,
                        duration_beats=note_dur,
                        velocity=vel,
                        channel=ch,
                    )
                )
        step_i += 1
        t = step_i * step_len
    if merge:
        return _sanitize_notes([n.model_copy(deep=True) for n in notes] + generated)
    return _sanitize_notes(generated)


def _apply_chord_stacks(
    notes: list[NoteEvent],
    *,
    intervals: Sequence[int] | None = None,
    scale_degrees: Sequence[int] | None = None,
    key: Key | str = "C",
    mode: str = "major",
    spread_octaves: int = 0,
    drop_voicing: int = 0,
    velocity_scale: float = 0.9,
    include_root: bool = True,
    seed: int = 0,
) -> list[NoteEvent]:
    del seed
    _raise_if_invalid(
        "chord_stacks",
        intervals=intervals,
        scale_degrees=scale_degrees,
        key=key,
        mode=mode,
        spread_octaves=spread_octaves,
        drop_voicing=drop_voicing,
        velocity_scale=velocity_scale,
        include_root=include_root,
    )

    scale_all: list[int] | None = None
    if scale_degrees is not None:
        resolved_key = _resolve_key(key, mode)
        pcs = set(resolved_key.pitch_classes)
        scale_all = [p for p in range(128) if (p % 12) in pcs]
    semitone_offsets = [
        int(i) for i in (intervals if intervals is not None else (4, 7))
    ]

    out: list[NoteEvent] = []
    for n in notes:
        voicing: list[int] = [int(n.pitch)] if include_root else []
        if scale_degrees is not None and scale_all:
            nearest_idx = min(
                range(len(scale_all)), key=lambda i: abs(scale_all[i] - int(n.pitch))
            )
            for deg in scale_degrees:
                idx = nearest_idx + int(deg)
                if 0 <= idx < len(scale_all):
                    voicing.append(scale_all[idx])
        else:
            for iv in semitone_offsets:
                p = int(n.pitch) + iv
                if 0 <= p <= 127:
                    voicing.append(p)
        voicing = sorted(set(voicing))
        if int(spread_octaves) > 0 and len(voicing) > 1:
            for i in range(1, len(voicing)):
                if i % 2 == 1:
                    voicing[i] = _clamp_pitch(voicing[i] + 12 * int(spread_octaves))
            voicing.sort()
        if int(drop_voicing) == 2 and len(voicing) >= 3:
            voicing[-2] = _clamp_pitch(voicing[-2] - 12)
            voicing.sort()
        elif int(drop_voicing) == 3 and len(voicing) >= 4:
            voicing[-3] = _clamp_pitch(voicing[-3] - 12)
            voicing.sort()
        for p in voicing:
            vel = (
                int(n.velocity)
                if p == int(n.pitch)
                else _clamp_velocity(n.velocity * float(velocity_scale))
            )
            out.append(
                n.model_copy(
                    deep=True, update={"pitch": _clamp_pitch(p), "velocity": vel}
                )
            )
    return _sanitize_notes(out)


def _apply_rhythm_generator(
    notes: list[NoteEvent],
    *,
    pattern: Sequence[int | float] | str | None = None,
    steps: int = 16,
    pulses: int = 5,
    step_beats: float = 0.25,
    bars: float = 1.0,
    beats_per_bar: float = 4.0,
    pitch: int = 36,
    velocity: int = 100,
    accent_velocity: int = 120,
    gate: float = 0.8,
    density: float = 1.0,
    channel: int = 0,
    merge: bool = False,
    seed: int = 0,
) -> list[NoteEvent]:
    _raise_if_invalid(
        "rhythm_generator",
        pattern=pattern,
        steps=steps,
        pulses=pulses,
        step_beats=step_beats,
        bars=bars,
        beats_per_bar=beats_per_bar,
        pitch=pitch,
        velocity=velocity,
        accent_velocity=accent_velocity,
        gate=gate,
        density=density,
        channel=channel,
        merge=merge,
    )

    grid: list[int] = []
    if isinstance(pattern, str):
        for ch_sym in pattern:
            if ch_sym in ("X", "2", "!"):
                grid.append(2)
            elif ch_sym in ("x", "1", "*"):
                grid.append(1)
            elif ch_sym in (".", "-", "0", "_"):
                grid.append(0)
    elif pattern is not None:
        grid = [int(v) for v in pattern]
    if not grid:
        mask = _bjorklund_pattern(int(pulses), int(steps), 0)
        grid = [2 if (m and i == 0) else (1 if m else 0) for i, m in enumerate(mask)]

    rng = np.random.default_rng(seed)
    step_len = float(step_beats)
    dur = step_len * float(gate)
    total_beats = float(bars) * float(beats_per_bar)
    p = _clamp_pitch(pitch)
    ch = max(0, min(15, int(channel)))

    generated: list[NoteEvent] = []
    idx = 0
    t = 0.0
    while t < total_beats - 1e-9:
        cell = grid[idx % len(grid)]
        if cell > 0 and float(rng.random()) <= float(density):
            vel = _clamp_velocity(accent_velocity if cell >= 2 else velocity)
            note_dur = min(dur, total_beats - t)
            if note_dur > 1e-6:
                generated.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=t,
                        duration_beats=note_dur,
                        velocity=vel,
                        channel=ch,
                    )
                )
        idx += 1
        t = idx * step_len
    if merge:
        return _sanitize_notes([n.model_copy(deep=True) for n in notes] + generated)
    return _sanitize_notes(generated)


def _apply_cc_modulator(
    notes: list[NoteEvent],
    cc_events: list[CCEvent],
    pitch_bends: list[PitchBendEvent],
    *,
    controller: int = 1,
    waveform: str = "sine",
    rate_beats: float = 4.0,
    min_value: int = 0,
    max_value: int = 127,
    step_beats: float = 0.25,
    start_beat: float = 0.0,
    end_beat: float | None = None,
    phase: float = 0.0,
    channel: int = 0,
    emit_pitch_bend: bool = False,
    semitone_range: float = 2.0,
    merge: bool = True,
    seed: int = 0,
) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
    _raise_if_invalid(
        "cc_modulator",
        controller=controller,
        waveform=waveform,
        rate_beats=rate_beats,
        min_value=min_value,
        max_value=max_value,
        step_beats=step_beats,
        start_beat=start_beat,
        end_beat=end_beat,
        phase=phase,
        channel=channel,
        emit_pitch_bend=emit_pitch_bend,
        semitone_range=semitone_range,
        merge=merge,
    )

    from vibewhl.core.modulation import LFO, emit_midi_cc, emit_midi_pitch_bend
    from vibewhl.core.timeline import Timeline

    tl = Timeline(bpm=120.0)
    # 120 BPM = 2 beats/sec -> rate_hz = 2.0 / rate_beats
    rate_hz = 2.0 / max(1e-4, float(rate_beats))
    lfo = LFO(
        rate_hz=rate_hz,
        waveform=str(waveform).strip().lower(),  # type: ignore[arg-type]
        phase=float(phase),
        bipolar=True,
        seed=int(seed),
    )
    inferred_end = (
        max((float(n.start_beat) + float(n.duration_beats) for n in notes), default=4.0)
        if end_beat is None
        else float(end_beat)
    )
    out_notes = [n.model_copy(deep=True) for n in notes]
    if emit_pitch_bend:
        new_bends = emit_midi_pitch_bend(
            lfo,
            tl,
            start_beat=float(start_beat),
            end_beat=inferred_end,
            step_beats=float(step_beats),
            semitone_range=float(semitone_range),
            channel=int(channel),
        )
        out_bends = (_copy_bends(pitch_bends) + new_bends) if merge else new_bends
        return out_notes, _copy_cc(cc_events), _sanitize_bends(out_bends)

    new_ccs = emit_midi_cc(
        lfo,
        tl,
        controller=int(controller),
        start_beat=float(start_beat),
        end_beat=inferred_end,
        step_beats=float(step_beats),
        min_value=int(min_value),
        max_value=int(max_value),
        channel=int(channel),
    )
    out_cc = (_copy_cc(cc_events) + new_ccs) if merge else new_ccs
    return out_notes, _sanitize_cc(out_cc), _copy_bends(pitch_bends)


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
    _stream_aware: bool = field(default=False, repr=False)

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
            raise LookupValidationError(
                f"MIDI FX stage '{self.name}' has no parameter '{param}'. Available: {avail}"
            )
        return self.params[param]

    def set_param(self, param: str, value: Any) -> MidiFXStage:
        if self._is_builtin and param not in self.params:
            avail = ", ".join(self.params) or "(none)"
            raise LookupValidationError(
                f"MIDI FX stage '{self.name}' has no parameter '{param}'. Available: {avail}"
            )
        if self._is_builtin and self.method_name is not None:
            validator = _BUILTIN_MIDI_FX_VALIDATORS.get(self.method_name)
            if validator is not None:
                candidate = dict(self.params)
                candidate[param] = value
                try:
                    param_errors = validator(**candidate)
                except TypeError as exc:
                    raise ParameterValidationError(
                        f"MIDI FX stage '{self.name}' invalid parameter '{param}': {exc}",
                        parameter=f"{self.name}.{param}",
                        value=value,
                        hint="Check parameter names and values for this MIDI FX stage.",
                        location=f"{self.name}.{param}",
                    ) from exc
                if param_errors:
                    err_param, message, hint = param_errors[0]
                    raise ParameterValidationError(
                        message,
                        parameter=f"{self.name}.{err_param}",
                        value=value,
                        hint=hint,
                        location=f"{self.name}.{err_param}",
                    )
        self.params[param] = value
        return self

    def clone(self) -> MidiFXStage:
        """Return an independent deep copy of this MIDI FX stage."""
        return copy.deepcopy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> MidiFXStage:
        cls = type(self)
        cloned = cls.__new__(cls)
        memo[id(self)] = cloned
        cloned.processor = copy.deepcopy(self.processor, memo)
        cloned.name = str(self.name)
        cloned.enabled = bool(self.enabled)
        cloned.seed = self.seed
        cloned.method_name = self.method_name
        cloned.params = copy.deepcopy(self.params, memo)
        cloned._is_builtin = bool(self._is_builtin)
        cloned._stream_aware = bool(self._stream_aware)
        return cloned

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
            if self._stream_aware:
                out_notes, out_cc, out_bends = self.processor(
                    copied_notes,
                    copied_cc,
                    copied_bends,
                    seed=effective_seed,
                    **self.params,
                    **extra_kwargs,
                )
                return (
                    _sanitize_notes(out_notes),
                    _sanitize_cc(out_cc),
                    _sanitize_bends(out_bends),
                )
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
        "note_echo",
        "pitch_transpose",
        "note_filter",
        "cc_mapper",
        "euclidean_generator",
    }
)


class MidiFXChain(StageChainMixin[MidiFXStage]):
    """Fluent, ordered MIDI FX chain operating non-destructively on MIDI event streams."""

    _stage_type = MidiFXStage
    _stage_name_prefixes = ()
    _missing_stage_error_cls = LookupValidationError
    _validation_location = "midi_fx"
    _validation_issue_code = "invalid_midi_fx_stage"
    _validation_issue_hint = "Add stages via MidiFXChain fluent methods or add_stage()."

    def __init__(self, *, seed: int = 0) -> None:
        self._stages: list[MidiFXStage] = []
        self.seed: int = int(seed)

    def clone(self) -> MidiFXChain:
        """Return an independent deep copy of this MIDI FX chain."""
        return copy.deepcopy(self)

    def freeze_payload(self) -> dict[str, Any]:
        """Return deterministic JSON-serializable state for track freeze hashing."""
        return {
            "type": f"{type(self).__module__}.{type(self).__qualname__}",
            "seed": int(self.seed),
            "stages": [
                {
                    "name": str(st.name),
                    "method_name": st.method_name,
                    "enabled": bool(st.enabled),
                    "seed": st.seed,
                    "params": dict(st.params),
                }
                for st in self._stages
            ],
        }

    def __deepcopy__(self, memo: dict[int, Any]) -> MidiFXChain:
        cloned = type(self)(seed=self.seed)
        memo[id(self)] = cloned
        cloned._stages = [copy.deepcopy(stage, memo) for stage in self._stages]
        return cloned

    @classmethod
    def stage_method_names(cls) -> frozenset[str]:
        """Return the read-only allowlist of built-in MIDI FX stage method names."""
        return _MIDI_FX_STAGE_METHODS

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
                raise ParameterValidationError(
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
        raise TypeValidationError(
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
        slot = self._apply_stage_update(stage, enabled=enabled, params=params)
        if seed is not _UNSET:
            slot.set_seed(seed)
        return self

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
            raise TypeValidationError(
                f"insert_stage() requires a MidiFXStage, got {type(stage).__name__}"
            )
        self._stages.insert(int(index), stage)
        return self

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
            raise TypeValidationError(
                f"add_stage() requires a callable, got {type(fn).__name__}"
            )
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
        fn: Callable[..., Any],
        method_name: str,
        params: dict[str, Any],
        *,
        enabled: bool = True,
        name: str | None = None,
        seed: int | None = None,
        stream_aware: bool = False,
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
                _stream_aware=bool(stream_aware),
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
            raise ParameterValidationError(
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
            Param(min=0.0, max=4.0, unit="ratio", description="Velocity multiplier"),
        ] = 1.0,
        offset: Annotated[
            int,
            Param(
                min=-127,
                max=127,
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
            Param(min=0.01, max=16.0, unit="ratio", description="Duration multiplier"),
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
            Param(
                min=-16.0,
                max=16.0,
                unit="beats",
                description="Signed duration offset in beats",
            ),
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

    def note_echo(
        self,
        *,
        delay_beats: Annotated[
            float,
            Param(
                min=1e-4,
                unit="beats",
                description="Time interval between successive MIDI echo repeats",
            ),
        ] = 0.5,
        repeats: Annotated[
            int,
            Param(
                min=1,
                max=64,
                unit="count",
                description="Number of delayed note repeats",
            ),
        ] = 3,
        velocity_decay: Annotated[
            float,
            Param(
                min=0.0,
                max=1.0,
                unit="ratio",
                description="Per-repeat velocity decay multiplier",
            ),
        ] = 0.7,
        pitch_step: Annotated[
            int,
            Param(
                min=-48,
                max=48,
                unit="semitones",
                description="Cumulative semitone transposition per repeat",
            ),
        ] = 0,
        include_original: Annotated[
            bool,
            Param(description="Keep the original dry note alongside echoed repeats"),
        ] = True,
        min_velocity: Annotated[
            int,
            Param(
                min=1,
                max=127,
                unit="velocity",
                description="Minimum velocity threshold below which repeats stop",
            ),
        ] = 1,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Repeat notes at ``delay_beats`` intervals with velocity decay and optional pitch stepping."""
        _raise_if_invalid(
            "note_echo",
            delay_beats=delay_beats,
            repeats=repeats,
            velocity_decay=velocity_decay,
            pitch_step=pitch_step,
            include_original=include_original,
            min_velocity=min_velocity,
        )
        return self._add_builtin(
            _apply_note_echo,
            "note_echo",
            {
                "delay_beats": float(delay_beats),
                "repeats": int(repeats),
                "velocity_decay": float(velocity_decay),
                "pitch_step": int(pitch_step),
                "include_original": bool(include_original),
                "min_velocity": int(min_velocity),
            },
            enabled=enabled,
            name=name,
        )

    echo = note_echo

    def pitch_transpose(
        self,
        *,
        semitones: Annotated[
            int,
            Param(
                min=-127,
                max=127,
                unit="semitones",
                description="Signed semitone transposition offset",
            ),
        ] = 0,
        octaves: Annotated[
            int,
            Param(
                min=-10,
                max=10,
                unit="octaves",
                description="Signed octave transposition offset",
            ),
        ] = 0,
        min_pitch: Annotated[
            int,
            Param(
                min=0,
                max=127,
                unit="midi",
                description="Lower MIDI pitch bound",
            ),
        ] = 0,
        max_pitch: Annotated[
            int,
            Param(
                min=0,
                max=127,
                unit="midi",
                description="Upper MIDI pitch bound",
            ),
        ] = 127,
        out_of_range: Annotated[
            OutOfRangeMode,
            Param(
                description="Handling for transposed notes outside [min_pitch, max_pitch]"
            ),
        ] = "clamp",
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Transpose notes by ``semitones`` and ``octaves`` with clamp, drop, or wrap bounds."""
        _raise_if_invalid(
            "pitch_transpose",
            semitones=semitones,
            octaves=octaves,
            min_pitch=min_pitch,
            max_pitch=max_pitch,
            out_of_range=out_of_range,
        )
        return self._add_builtin(
            _apply_pitch_transpose,
            "pitch_transpose",
            {
                "semitones": int(semitones),
                "octaves": int(octaves),
                "min_pitch": int(min_pitch),
                "max_pitch": int(max_pitch),
                "out_of_range": out_of_range,
            },
            enabled=enabled,
            name=name,
        )

    transpose = pitch_transpose

    def note_filter(
        self,
        *,
        min_pitch: Annotated[
            int,
            Param(
                min=0, max=127, unit="midi", description="Minimum MIDI pitch to pass"
            ),
        ] = 0,
        max_pitch: Annotated[
            int,
            Param(
                min=0, max=127, unit="midi", description="Maximum MIDI pitch to pass"
            ),
        ] = 127,
        min_velocity: Annotated[
            int,
            Param(
                min=1,
                max=127,
                unit="velocity",
                description="Minimum MIDI velocity to pass",
            ),
        ] = 1,
        max_velocity: Annotated[
            int,
            Param(
                min=1,
                max=127,
                unit="velocity",
                description="Maximum MIDI velocity to pass",
            ),
        ] = 127,
        channels: Annotated[
            Sequence[int] | None,
            Param(description="Optional allowlist of MIDI channels (0..15) to pass"),
        ] = None,
        invert: Annotated[
            bool,
            Param(
                description="Invert filter to reject matching notes instead of passing them"
            ),
        ] = False,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Filter notes by pitch range, velocity range, and MIDI channel allowlist."""
        _raise_if_invalid(
            "note_filter",
            min_pitch=min_pitch,
            max_pitch=max_pitch,
            min_velocity=min_velocity,
            max_velocity=max_velocity,
            channels=channels,
            invert=invert,
        )
        return self._add_builtin(
            _apply_note_filter,
            "note_filter",
            {
                "min_pitch": int(min_pitch),
                "max_pitch": int(max_pitch),
                "min_velocity": int(min_velocity),
                "max_velocity": int(max_velocity),
                "channels": None
                if channels is None
                else tuple(int(c) for c in channels),
                "invert": bool(invert),
            },
            enabled=enabled,
            name=name,
        )

    filter_notes = note_filter

    def cc_mapper(
        self,
        *,
        source_cc: Annotated[
            int,
            Param(
                min=0, max=127, unit="cc", description="Source MIDI CC number (0..127)"
            ),
        ] = 1,
        target_cc: Annotated[
            int,
            Param(
                min=0,
                max=127,
                unit="cc",
                description="Destination MIDI CC number (0..127)",
            ),
        ] = 1,
        scale: Annotated[
            float,
            Param(
                min=-4.0,
                max=4.0,
                unit="ratio",
                description="Linear scale factor applied after curve shaping",
            ),
        ] = 1.0,
        offset: Annotated[
            int,
            Param(min=-127, max=127, unit="cc", description="Signed CC value offset"),
        ] = 0,
        min_value: Annotated[
            int,
            Param(
                min=0, max=127, unit="cc", description="Minimum clamped output CC value"
            ),
        ] = 0,
        max_value: Annotated[
            int,
            Param(
                min=0, max=127, unit="cc", description="Maximum clamped output CC value"
            ),
        ] = 127,
        invert: Annotated[
            bool,
            Param(description="Invert normalized CC polarity before curve and scaling"),
        ] = False,
        curve: Annotated[
            float,
            Param(
                min=0.05,
                description="Power-curve exponent applied to normalized CC value",
            ),
        ] = 1.0,
        keep_source: Annotated[
            bool,
            Param(
                description="Retain original source CC events when remapping to a new target_cc"
            ),
        ] = False,
        channel: Annotated[
            int | None,
            Param(
                min=0,
                max=15,
                unit="channel",
                description="Optional MIDI channel filter (0..15); None matches all channels",
            ),
        ] = None,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Remap, scale, curve-shape, invert, and clamp MIDI CC event streams."""
        _raise_if_invalid(
            "cc_mapper",
            source_cc=source_cc,
            target_cc=target_cc,
            scale=scale,
            offset=offset,
            min_value=min_value,
            max_value=max_value,
            invert=invert,
            curve=curve,
            keep_source=keep_source,
            channel=channel,
        )
        return self._add_builtin(
            _apply_cc_mapper,
            "cc_mapper",
            {
                "source_cc": int(source_cc),
                "target_cc": int(target_cc),
                "scale": float(scale),
                "offset": int(offset),
                "min_value": int(min_value),
                "max_value": int(max_value),
                "invert": bool(invert),
                "curve": float(curve),
                "keep_source": bool(keep_source),
                "channel": None if channel is None else int(channel),
            },
            enabled=enabled,
            name=name,
            stream_aware=True,
        )

    cc_map = cc_mapper

    def euclidean_generator(
        self,
        *,
        pulses: Annotated[
            int,
            Param(
                min=0,
                max=256,
                unit="pulses",
                description="Number of active hits distributed across steps",
            ),
        ] = 4,
        steps: Annotated[
            int,
            Param(
                min=1,
                max=256,
                unit="steps",
                description="Total step length of one Euclidean cycle",
            ),
        ] = 16,
        rotation: Annotated[
            int,
            Param(
                min=-256,
                max=256,
                unit="steps",
                description="Cyclic step rotation offset",
            ),
        ] = 0,
        step_beats: Annotated[
            float,
            Param(
                min=1e-4,
                unit="beats",
                description="Duration of each grid step in beats",
            ),
        ] = 0.25,
        pitch: Annotated[
            int,
            Param(
                min=0, max=127, unit="midi", description="MIDI pitch of generated notes"
            ),
        ] = 36,
        velocity: Annotated[
            int,
            Param(
                min=1,
                max=127,
                unit="velocity",
                description="MIDI velocity of generated notes",
            ),
        ] = 100,
        gate: Annotated[
            float,
            Param(
                min=0.05,
                max=1.0,
                unit="ratio",
                description="Note duration fraction of each step",
            ),
        ] = 0.8,
        bars: Annotated[
            float,
            Param(min=0.0625, unit="bars", description="Total pattern span in bars"),
        ] = 1.0,
        beats_per_bar: Annotated[
            float,
            Param(
                min=1.0, unit="beats", description="Beats per bar for span calculation"
            ),
        ] = 4.0,
        channel: Annotated[
            int,
            Param(min=0, max=15, unit="channel", description="MIDI channel (0..15)"),
        ] = 0,
        merge: Annotated[
            bool,
            Param(
                description="Merge generated notes with incoming notes instead of replacing"
            ),
        ] = False,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Generate a deterministic Bjorklund Euclidean rhythm note pattern."""
        _raise_if_invalid(
            "euclidean_generator",
            pulses=pulses,
            steps=steps,
            rotation=rotation,
            step_beats=step_beats,
            pitch=pitch,
            velocity=velocity,
            gate=gate,
            bars=bars,
            beats_per_bar=beats_per_bar,
            channel=channel,
            merge=merge,
        )
        return self._add_builtin(
            _apply_euclidean_generator,
            "euclidean_generator",
            {
                "pulses": int(pulses),
                "steps": int(steps),
                "rotation": int(rotation),
                "step_beats": float(step_beats),
                "pitch": int(pitch),
                "velocity": int(velocity),
                "gate": float(gate),
                "bars": float(bars),
                "beats_per_bar": float(beats_per_bar),
                "channel": int(channel),
                "merge": bool(merge),
            },
            enabled=enabled,
            name=name,
        )

    euclidean = euclidean_generator

    def strum(
        self,
        *,
        spread_beats: Annotated[float, Param(min=0.0, max=4.0, unit="beats")] = 0.06,
        direction: Literal["down", "up", "alternate", "random"] = "down",
        velocity_ramp: Annotated[float, Param(min=-1.0, max=1.0)] = -0.08,
        chord_window_beats: Annotated[
            float, Param(min=0.0, max=1.0, unit="beats")
        ] = 0.02,
        preserve_end: bool = True,
        seed: int | None = None,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Stagger simultaneous chord notes into realistic strums."""
        _raise_if_invalid(
            "strum",
            spread_beats=spread_beats,
            direction=direction,
            velocity_ramp=velocity_ramp,
            chord_window_beats=chord_window_beats,
            preserve_end=preserve_end,
        )
        return self._add_builtin(
            _apply_strum,
            "strum",
            {
                "spread_beats": float(spread_beats),
                "direction": str(direction).strip().lower(),
                "velocity_ramp": float(velocity_ramp),
                "chord_window_beats": float(chord_window_beats),
                "preserve_end": bool(preserve_end),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def melody_generator(
        self,
        *,
        key: Key | str = "C",
        mode: str = "minor",
        bars: Annotated[float, Param(min=0.25, unit="bars")] = 2.0,
        beats_per_bar: Annotated[float, Param(min=1.0, max=32.0)] = 4.0,
        step_beats: Annotated[float, Param(min=1e-4, unit="beats")] = 0.5,
        density: Annotated[float, Param(min=0.0, max=1.0)] = 0.7,
        low_pitch: Annotated[int, Param(min=0, max=127, unit="midi")] = 60,
        high_pitch: Annotated[int, Param(min=0, max=127, unit="midi")] = 79,
        max_leap: Annotated[int, Param(min=1, max=48, unit="semitones")] = 5,
        velocity: Annotated[int, Param(min=1, max=127)] = 96,
        gate: Annotated[float, Param(min=0.05, max=2.0, unit="ratio")] = 0.85,
        channel: Annotated[int, Param(min=0, max=15)] = 0,
        merge: bool = False,
        seed: int | None = None,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Generate a deterministic scale-aware melodic phrase."""
        _raise_if_invalid(
            "melody_generator",
            key=key,
            mode=mode,
            bars=bars,
            beats_per_bar=beats_per_bar,
            step_beats=step_beats,
            density=density,
            low_pitch=low_pitch,
            high_pitch=high_pitch,
            max_leap=max_leap,
            velocity=velocity,
            gate=gate,
            channel=channel,
            merge=merge,
        )
        return self._add_builtin(
            _apply_melody_generator,
            "melody_generator",
            {
                "key": key,
                "mode": str(mode),
                "bars": float(bars),
                "beats_per_bar": float(beats_per_bar),
                "step_beats": float(step_beats),
                "density": float(density),
                "low_pitch": int(low_pitch),
                "high_pitch": int(high_pitch),
                "max_leap": int(max_leap),
                "velocity": int(velocity),
                "gate": float(gate),
                "channel": int(channel),
                "merge": bool(merge),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def chord_stacks(
        self,
        *,
        intervals: Sequence[int] | None = None,
        scale_degrees: Sequence[int] | None = None,
        key: Key | str = "C",
        mode: str = "major",
        spread_octaves: Annotated[int, Param(min=0, max=4)] = 0,
        drop_voicing: Annotated[int, Param(min=0, max=4)] = 0,
        velocity_scale: Annotated[float, Param(min=0.0, max=2.0)] = 0.9,
        include_root: bool = True,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Stack chromatic intervals or diatonic scale degrees onto incoming notes."""
        _raise_if_invalid(
            "chord_stacks",
            intervals=intervals,
            scale_degrees=scale_degrees,
            key=key,
            mode=mode,
            spread_octaves=spread_octaves,
            drop_voicing=drop_voicing,
            velocity_scale=velocity_scale,
            include_root=include_root,
        )
        return self._add_builtin(
            _apply_chord_stacks,
            "chord_stacks",
            {
                "intervals": None if intervals is None else [int(i) for i in intervals],
                "scale_degrees": None
                if scale_degrees is None
                else [int(d) for d in scale_degrees],
                "key": key,
                "mode": str(mode),
                "spread_octaves": int(spread_octaves),
                "drop_voicing": int(drop_voicing),
                "velocity_scale": float(velocity_scale),
                "include_root": bool(include_root),
            },
            enabled=enabled,
            name=name,
        )

    def rhythm_generator(
        self,
        *,
        pattern: Sequence[int | float] | str | None = None,
        steps: Annotated[int, Param(min=1, max=256)] = 16,
        pulses: Annotated[int, Param(min=0, max=256)] = 5,
        step_beats: Annotated[float, Param(min=1e-4, unit="beats")] = 0.25,
        bars: Annotated[float, Param(min=0.25, unit="bars")] = 1.0,
        beats_per_bar: Annotated[float, Param(min=1.0, max=32.0)] = 4.0,
        pitch: Annotated[int, Param(min=0, max=127, unit="midi")] = 36,
        velocity: Annotated[int, Param(min=1, max=127)] = 100,
        accent_velocity: Annotated[int, Param(min=1, max=127)] = 120,
        gate: Annotated[float, Param(min=0.05, max=2.0, unit="ratio")] = 0.8,
        density: Annotated[float, Param(min=0.0, max=1.0)] = 1.0,
        channel: Annotated[int, Param(min=0, max=15)] = 0,
        merge: bool = False,
        seed: int | None = None,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Generate a deterministic rhythmic grid or accented Euclidean pattern."""
        _raise_if_invalid(
            "rhythm_generator",
            pattern=pattern,
            steps=steps,
            pulses=pulses,
            step_beats=step_beats,
            bars=bars,
            beats_per_bar=beats_per_bar,
            pitch=pitch,
            velocity=velocity,
            accent_velocity=accent_velocity,
            gate=gate,
            density=density,
            channel=channel,
            merge=merge,
        )
        pat_val: list[int] | str | None
        if isinstance(pattern, str):
            pat_val = pattern
        elif pattern is not None:
            pat_val = [int(v) for v in pattern]
        else:
            pat_val = None
        return self._add_builtin(
            _apply_rhythm_generator,
            "rhythm_generator",
            {
                "pattern": pat_val,
                "steps": int(steps),
                "pulses": int(pulses),
                "step_beats": float(step_beats),
                "bars": float(bars),
                "beats_per_bar": float(beats_per_bar),
                "pitch": int(pitch),
                "velocity": int(velocity),
                "accent_velocity": int(accent_velocity),
                "gate": float(gate),
                "density": float(density),
                "channel": int(channel),
                "merge": bool(merge),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def cc_modulator(
        self,
        *,
        controller: Annotated[int, Param(min=0, max=127)] = 1,
        waveform: Literal["sine", "tri", "saw", "square", "sh"] = "sine",
        rate_beats: Annotated[float, Param(min=1e-4, unit="beats")] = 4.0,
        min_value: Annotated[int, Param(min=0, max=127)] = 0,
        max_value: Annotated[int, Param(min=0, max=127)] = 127,
        step_beats: Annotated[float, Param(min=1e-4, unit="beats")] = 0.25,
        start_beat: Annotated[float, Param(min=0.0, unit="beats")] = 0.0,
        end_beat: Annotated[float | None, Param(min=0.0, unit="beats")] = None,
        phase: Annotated[float, Param(min=0.0, max=1.0)] = 0.0,
        channel: Annotated[int, Param(min=0, max=15)] = 0,
        emit_pitch_bend: bool = False,
        semitone_range: Annotated[float, Param(min=0.0, max=48.0)] = 2.0,
        merge: bool = True,
        seed: int | None = None,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Emit beat-grid MIDI CC or pitch-bend modulation events from an LFO."""
        _raise_if_invalid(
            "cc_modulator",
            controller=controller,
            waveform=waveform,
            rate_beats=rate_beats,
            min_value=min_value,
            max_value=max_value,
            step_beats=step_beats,
            start_beat=start_beat,
            end_beat=end_beat,
            phase=phase,
            channel=channel,
            emit_pitch_bend=emit_pitch_bend,
            semitone_range=semitone_range,
            merge=merge,
        )
        return self._add_builtin(
            _apply_cc_modulator,
            "cc_modulator",
            {
                "controller": int(controller),
                "waveform": str(waveform).strip().lower(),
                "rate_beats": float(rate_beats),
                "min_value": int(min_value),
                "max_value": int(max_value),
                "step_beats": float(step_beats),
                "start_beat": float(start_beat),
                "end_beat": None if end_beat is None else float(end_beat),
                "phase": float(phase),
                "channel": int(channel),
                "emit_pitch_bend": bool(emit_pitch_bend),
                "semitone_range": float(semitone_range),
                "merge": bool(merge),
            },
            enabled=enabled,
            name=name,
            seed=seed,
            stream_aware=True,
        )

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
        raise ParameterValidationError(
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
                raise ParameterValidationError(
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
            raise ParameterValidationError(
                f"MidiFXChain.from_preset() requires kind='midi_fx_chain', got '{preset.kind}'."
            )
        raw = dict(preset.params)
        chain = cls(seed=int(raw.get("seed", 0)))
        stages_raw = raw.get("stages", [])
        if not isinstance(stages_raw, list):
            raise TypeValidationError(
                f"MidiFXChain preset '{preset.name}' field 'stages' must be a list."
            )
        for idx, entry in enumerate(stages_raw):
            if not isinstance(entry, Mapping):
                raise TypeValidationError(
                    f"MidiFXChain preset '{preset.name}' stage {idx} must be a mapping."
                )
            stage_type = entry.get("type")
            if (
                not isinstance(stage_type, str)
                or stage_type.startswith("_")
                or stage_type not in ALLOWED_MIDI_FX_STAGES
            ):
                valid = ", ".join(sorted(ALLOWED_MIDI_FX_STAGES))
                raise ParameterValidationError(
                    f"Unknown or disallowed MidiFXChain stage '{stage_type}' in preset '{preset.name}'. "
                    f"Supported stages: {valid}"
                )
            stage_params = entry.get("params", {})
            if not isinstance(stage_params, Mapping):
                raise TypeValidationError(
                    f"Invalid params for MidiFXChain stage '{stage_type}' in preset '{preset.name}': expected a mapping."
                )
            validated_params: dict[str, Any] = {}
            for key, value in stage_params.items():
                if not isinstance(key, str):
                    raise TypeValidationError(
                        f"Invalid parameter name {key!r} for MidiFXChain stage '{stage_type}' in preset '{preset.name}'."
                    )
                if not cls._is_json_safe(value):
                    raise ParameterValidationError(
                        f"Non-JSON-safe parameter '{key}' for MidiFXChain stage '{stage_type}' in preset '{preset.name}'."
                    )
                validated_params[key] = value

            method = getattr(chain, stage_type)
            sig = inspect.signature(method)
            accepted = set(sig.parameters) - {"enabled", "name", "seed"}
            unknown = sorted(set(validated_params) - accepted)
            if unknown:
                raise ParameterValidationError(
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
                raise ParameterValidationError(
                    f"Invalid parameters for MidiFXChain stage '{stage_type}' in preset '{preset.name}': {exc}"
                ) from exc
            if "seed" not in sig.parameters and stage_seed is not None:
                chain.stages[-1].set_seed(int(stage_seed))
        return chain

    def quantize(
        self,
        *,
        grid_beats: Annotated[float, Param(min=1e-4, unit="beats")] = 0.25,
        strength: Annotated[float, Param(min=0.0, max=1.0)] = 1.0,
        swing: Annotated[float, Param(min=-1.0, max=1.0)] = 0.0,
        quantize_end: bool = False,
        sensitivity: Annotated[float, Param(min=0.0, max=1.0)] = 1.0,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Quantize note timing with swing, note-end snapping, and sensitivity window."""
        from vibewhl.theory.groove import quantize_notes

        g_val = float(grid_beats)
        if g_val <= 0.0:
            raise ParameterValidationError(
                f"quantize grid_beats must be > 0, got {grid_beats}"
            )
        params: dict[str, Any] = {
            "grid_beats": g_val,
            "strength": float(np.clip(strength, 0.0, 1.0)),
            "swing": float(np.clip(swing, -1.0, 1.0)),
            "quantize_end": bool(quantize_end),
            "sensitivity": float(np.clip(sensitivity, 0.0, 1.0)),
        }

        def _fn(
            notes: list[NoteEvent],
            *,
            grid_beats: float,
            strength: float,
            swing: float,
            quantize_end: bool,
            sensitivity: float,
            seed: int = 0,
        ) -> list[NoteEvent]:
            _ = seed
            return quantize_notes(
                notes,
                grid_beats=float(grid_beats),
                strength=float(strength),
                swing=float(swing),
                quantize_end=bool(quantize_end),
                sensitivity=float(sensitivity),
            )

        return self._add_builtin(_fn, "quantize", params, enabled=enabled, name=name)

    def groove(
        self,
        *,
        groove: str = "mpc_swing",
        quantize: Annotated[float, Param(min=0.0, max=1.0)] = 0.0,
        global_amount: Annotated[float, Param(min=0.0, max=2.0)] = 1.0,
        beats_per_bar: Annotated[int, Param(min=1, max=32)] = 4,
        seed: int | None = None,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Apply a named :class:`GrooveTemplate` preset to incoming MIDI notes."""
        from vibewhl.theory.groove import apply_groove

        params: dict[str, Any] = {
            "groove": str(groove),
            "quantize": float(np.clip(quantize, 0.0, 1.0)),
            "global_amount": float(np.clip(global_amount, 0.0, 2.0)),
            "beats_per_bar": max(1, int(beats_per_bar)),
        }

        def _fn(
            notes: list[NoteEvent],
            *,
            groove: str,
            quantize: float,
            global_amount: float,
            beats_per_bar: int,
            seed: int = 0,
        ) -> list[NoteEvent]:
            if not notes:
                return notes
            return apply_groove(
                notes,
                str(groove),
                beats_per_bar=int(beats_per_bar),
                quantize=float(quantize),
                global_amount=float(global_amount),
                seed=int(seed),
            )

        return self._add_builtin(
            _fn, "groove", params, enabled=enabled, name=name, seed=seed
        )

    def mpe_expression(
        self,
        *,
        pitch_bend_scale: Annotated[float, Param(min=0.0, max=4.0)] = 1.0,
        pitch_bend_offset: Annotated[float, Param(min=-24.0, max=24.0)] = 0.0,
        timbre_scale: Annotated[float, Param(min=0.0, max=4.0)] = 1.0,
        timbre_offset: Annotated[float, Param(min=-1.0, max=1.0)] = 0.0,
        pressure_scale: Annotated[float, Param(min=0.0, max=4.0)] = 1.0,
        pressure_offset: Annotated[float, Param(min=-1.0, max=1.0)] = 0.0,
        pan_spread: Annotated[float, Param(min=0.0, max=1.0)] = 0.0,
        assign_mpe_channels: bool = False,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Transform per-note MPE expression fields and optionally assign MPE member channels."""
        from vibewhl.core.midi_fx_rack import apply_mpe_expression

        params: dict[str, Any] = {
            "pitch_bend_scale": float(pitch_bend_scale),
            "pitch_bend_offset": float(pitch_bend_offset),
            "timbre_scale": float(timbre_scale),
            "timbre_offset": float(timbre_offset),
            "pressure_scale": float(pressure_scale),
            "pressure_offset": float(pressure_offset),
            "pan_spread": float(pan_spread),
            "assign_mpe_channels": bool(assign_mpe_channels),
        }

        def _fn(
            notes: list[NoteEvent],
            *,
            pitch_bend_scale: float,
            pitch_bend_offset: float,
            timbre_scale: float,
            timbre_offset: float,
            pressure_scale: float,
            pressure_offset: float,
            pan_spread: float,
            assign_mpe_channels: bool,
            seed: int = 0,
        ) -> list[NoteEvent]:
            _ = seed
            return apply_mpe_expression(
                notes,
                pitch_bend_scale=pitch_bend_scale,
                pitch_bend_offset=pitch_bend_offset,
                timbre_scale=timbre_scale,
                timbre_offset=timbre_offset,
                pressure_scale=pressure_scale,
                pressure_offset=pressure_offset,
                pan_spread=pan_spread,
                assign_mpe_channels=assign_mpe_channels,
            )

        return self._add_builtin(
            _fn, "mpe_expression", params, enabled=enabled, name=name
        )

    def note_adder(
        self,
        *,
        mode: Literal["scale", "manual", "cluster"] = "scale",
        key: Key | str = "C",
        scale_mode: str = "minor",
        intervals: Sequence[int] | None = None,
        cluster_size: Annotated[int, Param(min=2, max=8)] = 4,
        cluster_spread: Annotated[int, Param(min=1, max=4)] = 2,
        animate_beats: Annotated[float, Param(min=0.0, max=4.0, unit="beats")] = 0.0,
        animate_mode: Literal["up", "down", "spread", "random"] = "up",
        velocity_decay: Annotated[float, Param(min=0.2, max=1.0)] = 0.9,
        humanize_beats: Annotated[float, Param(min=0.0, max=0.25, unit="beats")] = 0.0,
        humanize_velocity: Annotated[int, Param(min=0, max=40)] = 0,
        include_root: bool = True,
        seed: int | None = None,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Expand incoming MIDI notes into chords or clusters (Aquanode NoteAdder-inspired)."""
        adder = NoteAdder(
            mode=mode,
            key=key,
            scale_mode=scale_mode,
            intervals=intervals,
            cluster_size=cluster_size,
            cluster_spread=cluster_spread,
            animate_beats=animate_beats,
            animate_mode=animate_mode,
            velocity_decay=velocity_decay,
            humanize_beats=humanize_beats,
            humanize_velocity=humanize_velocity,
            include_root=include_root,
            seed=0 if seed is None else int(seed),
        )
        key_str = f"{key.tonic} {key.mode}" if isinstance(key, Key) else str(key)
        params: dict[str, Any] = {
            "mode": adder.mode,
            "key": key_str,
            "scale_mode": adder.scale_mode,
            "intervals": list(adder.intervals) if adder.intervals is not None else None,
            "cluster_size": int(adder.cluster_size),
            "cluster_spread": int(adder.cluster_spread),
            "animate_beats": float(adder.animate_beats),
            "animate_mode": adder.animate_mode,
            "velocity_decay": float(adder.velocity_decay),
            "humanize_beats": float(adder.humanize_beats),
            "humanize_velocity": int(adder.humanize_velocity),
            "include_root": bool(adder.include_root),
        }

        def _fn(
            notes: list[NoteEvent],
            *,
            mode: Literal["scale", "manual", "cluster"],
            key: str,
            scale_mode: str,
            intervals: Sequence[int] | None,
            cluster_size: int,
            cluster_spread: int,
            animate_beats: float,
            animate_mode: Literal["up", "down", "spread", "random"],
            velocity_decay: float,
            humanize_beats: float,
            humanize_velocity: int,
            include_root: bool,
            seed: int = 0,
        ) -> list[NoteEvent]:
            return note_adder(
                notes,
                mode=mode,
                key=key,
                scale_mode=scale_mode,
                intervals=intervals,
                cluster_size=cluster_size,
                cluster_spread=cluster_spread,
                animate_beats=animate_beats,
                animate_mode=animate_mode,
                velocity_decay=velocity_decay,
                humanize_beats=humanize_beats,
                humanize_velocity=humanize_velocity,
                include_root=include_root,
                seed=seed,
            )

        return self._add_builtin(
            _fn, "note_adder", params, enabled=enabled, name=name, seed=seed
        )

    def midi_bloom(
        self,
        *,
        bloom_voices: Annotated[int, Param(min=2, max=12)] = 5,
        spread_beats: Annotated[float, Param(min=0.05, max=4.0, unit="beats")] = 0.5,
        key: Key | str = "C",
        scale_mode: str = "minor",
        octave_span: Annotated[int, Param(min=1, max=3)] = 2,
        velocity_curve: Annotated[float, Param(min=0.3, max=1.0)] = 0.85,
        seed: int | None = None,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Organic expanding harmonic/arpeggiated note blooms (Aquanode MidiBloom)."""
        bloom = MidiBloom(
            bloom_voices=bloom_voices,
            spread_beats=spread_beats,
            key=key,
            scale_mode=scale_mode,
            octave_span=octave_span,
            velocity_curve=velocity_curve,
            seed=0 if seed is None else int(seed),
        )
        key_str = f"{key.tonic} {key.mode}" if isinstance(key, Key) else str(key)
        params: dict[str, Any] = {
            "bloom_voices": int(bloom.bloom_voices),
            "spread_beats": float(bloom.spread_beats),
            "key": key_str,
            "scale_mode": bloom.scale_mode,
            "octave_span": int(bloom.octave_span),
            "velocity_curve": float(bloom.velocity_curve),
        }

        def _fn(
            notes: list[NoteEvent],
            *,
            bloom_voices: int,
            spread_beats: float,
            key: str,
            scale_mode: str,
            octave_span: int,
            velocity_curve: float,
            seed: int = 0,
        ) -> list[NoteEvent]:
            return midi_bloom(
                notes,
                bloom_voices=bloom_voices,
                spread_beats=spread_beats,
                key=key,
                scale_mode=scale_mode,
                octave_span=octave_span,
                velocity_curve=velocity_curve,
                seed=seed,
            )

        return self._add_builtin(
            _fn, "midi_bloom", params, enabled=enabled, name=name, seed=seed
        )

    def midi_rain(
        self,
        *,
        density: Annotated[float, Param(min=0.5, max=32.0)] = 4.0,
        bars: Annotated[float, Param(min=0.25, max=16.0, unit="bars")] = 2.0,
        beats_per_bar: Annotated[float, Param(min=1.0, max=12.0)] = 4.0,
        key: Key | str = "C",
        scale_mode: str = "minor",
        low_pitch: Annotated[int, Param(min=24, max=96)] = 48,
        high_pitch: Annotated[int, Param(min=36, max=115)] = 84,
        min_velocity: Annotated[int, Param(min=1, max=127)] = 45,
        max_velocity: Annotated[int, Param(min=1, max=127)] = 105,
        note_beats: Annotated[float, Param(min=0.05, max=2.0, unit="beats")] = 0.25,
        merge: bool = True,
        seed: int | None = None,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Stochastic rainfall note generator constrained to scale/density (Aquanode MidiRain)."""
        rain = MidiRain(
            density=density,
            bars=bars,
            beats_per_bar=beats_per_bar,
            key=key,
            scale_mode=scale_mode,
            low_pitch=low_pitch,
            high_pitch=high_pitch,
            min_velocity=min_velocity,
            max_velocity=max_velocity,
            note_beats=note_beats,
            merge=merge,
            seed=0 if seed is None else int(seed),
        )
        key_str = f"{key.tonic} {key.mode}" if isinstance(key, Key) else str(key)
        params: dict[str, Any] = {
            "density": float(rain.density),
            "bars": float(rain.bars),
            "beats_per_bar": float(rain.beats_per_bar),
            "key": key_str,
            "scale_mode": rain.scale_mode,
            "low_pitch": int(rain.low_pitch),
            "high_pitch": int(rain.high_pitch),
            "min_velocity": int(rain.min_velocity),
            "max_velocity": int(rain.max_velocity),
            "note_beats": float(rain.note_beats),
            "merge": bool(rain.merge),
        }

        def _fn(
            notes: list[NoteEvent],
            *,
            density: float,
            bars: float,
            beats_per_bar: float,
            key: str,
            scale_mode: str,
            low_pitch: int,
            high_pitch: int,
            min_velocity: int,
            max_velocity: int,
            note_beats: float,
            merge: bool,
            seed: int = 0,
        ) -> list[NoteEvent]:
            return midi_rain(
                notes,
                density=density,
                bars=bars,
                beats_per_bar=beats_per_bar,
                key=key,
                scale_mode=scale_mode,
                low_pitch=low_pitch,
                high_pitch=high_pitch,
                min_velocity=min_velocity,
                max_velocity=max_velocity,
                note_beats=note_beats,
                merge=merge,
                seed=seed,
            )

        return self._add_builtin(
            _fn, "midi_rain", params, enabled=enabled, name=name, seed=seed
        )

    def midi_stamp(
        self,
        *,
        pattern: Sequence[int | float] | str = "X..x..x.X.x...x.",
        step_beats: Annotated[float, Param(min=0.0625, max=2.0, unit="beats")] = 0.25,
        gate: Annotated[float, Param(min=0.1, max=1.0)] = 0.75,
        accent_boost: Annotated[float, Param(min=1.0, max=1.5)] = 1.18,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Rhythmic pattern stamper onto incoming pitch/chord events (Aquanode MidiStamp)."""
        stamp = MidiStamp(
            pattern=pattern,
            step_beats=step_beats,
            gate=gate,
            accent_boost=accent_boost,
        )
        params: dict[str, Any] = {
            "pattern": list(stamp.grid),
            "step_beats": float(stamp.step_beats),
            "gate": float(stamp.gate),
            "accent_boost": float(stamp.accent_boost),
        }

        def _fn(
            notes: list[NoteEvent],
            *,
            pattern: Sequence[int | float] | str,
            step_beats: float,
            gate: float,
            accent_boost: float,
            seed: int = 0,
        ) -> list[NoteEvent]:
            _ = seed
            return midi_stamp(
                notes,
                pattern=pattern,
                step_beats=step_beats,
                gate=gate,
                accent_boost=accent_boost,
            )

        return self._add_builtin(_fn, "midi_stamp", params, enabled=enabled, name=name)

    def note_random(
        self,
        *,
        pitch_range: Annotated[int, Param(min=0, max=24)] = 5,
        octave_chance: Annotated[float, Param(min=0.0, max=1.0)] = 0.15,
        velocity_jitter: Annotated[int, Param(min=0, max=64)] = 14,
        probability: Annotated[float, Param(min=0.0, max=1.0)] = 0.9,
        key: Key | str | None = None,
        scale_mode: str = "minor",
        seed: int | None = None,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Seeded random pitch/octave/velocity/probability mutator (Aquanode NoteRandom)."""
        nr = NoteRandom(
            pitch_range=pitch_range,
            octave_chance=octave_chance,
            velocity_jitter=velocity_jitter,
            probability=probability,
            key=key,
            scale_mode=scale_mode,
            seed=0 if seed is None else int(seed),
        )
        key_str = (
            f"{key.tonic} {key.mode}"
            if isinstance(key, Key)
            else (None if key is None else str(key))
        )
        params: dict[str, Any] = {
            "pitch_range": int(nr.pitch_range),
            "octave_chance": float(nr.octave_chance),
            "velocity_jitter": int(nr.velocity_jitter),
            "probability": float(nr.probability),
            "key": key_str,
            "scale_mode": nr.scale_mode,
        }

        def _fn(
            notes: list[NoteEvent],
            *,
            pitch_range: int,
            octave_chance: float,
            velocity_jitter: int,
            probability: float,
            key: str | None,
            scale_mode: str,
            seed: int = 0,
        ) -> list[NoteEvent]:
            return note_random(
                notes,
                pitch_range=pitch_range,
                octave_chance=octave_chance,
                velocity_jitter=velocity_jitter,
                probability=probability,
                key=key,
                scale_mode=scale_mode,
                seed=seed,
            )

        return self._add_builtin(
            _fn, "note_random", params, enabled=enabled, name=name, seed=seed
        )

    def super_midi(
        self,
        *,
        chord_intervals: Sequence[int] = (0, 7, 12),
        strum_beats: Annotated[float, Param(min=0.0, max=0.5, unit="beats")] = 0.04,
        echo_repeats: Annotated[int, Param(min=0, max=8)] = 2,
        echo_delay_beats: Annotated[
            float, Param(min=0.0625, max=2.0, unit="beats")
        ] = 0.375,
        echo_decay: Annotated[float, Param(min=0.2, max=0.95)] = 0.65,
        arp_step_beats: Annotated[float, Param(min=0.0, max=1.0, unit="beats")] = 0.0,
        seed: int | None = None,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Multi-lane chord/arp/strum/echo MIDI transformer (Aquanode SuperMidi)."""
        sm = SuperMidi(
            chord_intervals=chord_intervals,
            strum_beats=strum_beats,
            echo_repeats=echo_repeats,
            echo_delay_beats=echo_delay_beats,
            echo_decay=echo_decay,
            arp_step_beats=arp_step_beats,
            seed=0 if seed is None else int(seed),
        )
        params: dict[str, Any] = {
            "chord_intervals": list(sm.chord_intervals),
            "strum_beats": float(sm.strum_beats),
            "echo_repeats": int(sm.echo_repeats),
            "echo_delay_beats": float(sm.echo_delay_beats),
            "echo_decay": float(sm.echo_decay),
            "arp_step_beats": float(sm.arp_step_beats),
        }

        def _fn(
            notes: list[NoteEvent],
            *,
            chord_intervals: Sequence[int],
            strum_beats: float,
            echo_repeats: int,
            echo_delay_beats: float,
            echo_decay: float,
            arp_step_beats: float,
            seed: int = 0,
        ) -> list[NoteEvent]:
            return super_midi(
                notes,
                chord_intervals=chord_intervals,
                strum_beats=strum_beats,
                echo_repeats=echo_repeats,
                echo_delay_beats=echo_delay_beats,
                echo_decay=echo_decay,
                arp_step_beats=arp_step_beats,
                seed=seed,
            )

        return self._add_builtin(
            _fn, "super_midi", params, enabled=enabled, name=name, seed=seed
        )

    def euclid_seq(
        self,
        *,
        steps: Annotated[int, Param(min=1, max=64)] = 16,
        pulses: Annotated[int, Param(min=1, max=64)] = 5,
        rotation: Annotated[int, Param(min=-64, max=64)] = 0,
        step_beats: Annotated[float, Param(min=0.0625, max=2.0, unit="beats")] = 0.25,
        bars: Annotated[float, Param(min=0.25, max=16.0, unit="bars")] = 1.0,
        beats_per_bar: Annotated[float, Param(min=1.0, max=12.0)] = 4.0,
        pitches: Sequence[int] = (60,),
        velocity: Annotated[int, Param(min=1, max=127)] = 100,
        gate: Annotated[float, Param(min=0.1, max=1.0)] = 0.75,
        merge: bool = False,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Euclidean rhythm generator/sequencer MIDI stage (Aquanode EuclidSeq)."""
        eq = EuclidSeq(
            steps=steps,
            pulses=pulses,
            rotation=rotation,
            step_beats=step_beats,
            bars=bars,
            beats_per_bar=beats_per_bar,
            pitches=pitches,
            velocity=velocity,
            gate=gate,
            merge=merge,
        )
        params: dict[str, Any] = {
            "steps": int(eq.steps),
            "pulses": int(eq.pulses),
            "rotation": int(eq.rotation),
            "step_beats": float(eq.step_beats),
            "bars": float(eq.bars),
            "beats_per_bar": float(eq.beats_per_bar),
            "pitches": list(eq.pitches),
            "velocity": int(eq.velocity),
            "gate": float(eq.gate),
            "merge": bool(eq.merge),
        }

        def _fn(
            notes: list[NoteEvent],
            *,
            steps: int,
            pulses: int,
            rotation: int,
            step_beats: float,
            bars: float,
            beats_per_bar: float,
            pitches: Sequence[int],
            velocity: int,
            gate: float,
            merge: bool,
            seed: int = 0,
        ) -> list[NoteEvent]:
            _ = seed
            return euclid_seq(
                notes,
                steps=steps,
                pulses=pulses,
                rotation=rotation,
                step_beats=step_beats,
                bars=bars,
                beats_per_bar=beats_per_bar,
                pitches=pitches,
                velocity=velocity,
                gate=gate,
                merge=merge,
            )

        return self._add_builtin(_fn, "euclid_seq", params, enabled=enabled, name=name)

    def step_seq(
        self,
        *,
        pitches: Sequence[int | None] = (60, None, 63, 67, None, 65, 63, 60),
        velocities: Sequence[int] | None = None,
        step_beats: Annotated[float, Param(min=0.0625, max=2.0, unit="beats")] = 0.25,
        bars: Annotated[float, Param(min=0.25, max=16.0, unit="bars")] = 1.0,
        beats_per_bar: Annotated[float, Param(min=1.0, max=12.0)] = 4.0,
        gate: Annotated[float, Param(min=0.1, max=1.0)] = 0.8,
        swing: Annotated[float, Param(min=0.0, max=0.5)] = 0.0,
        merge: bool = False,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Programmable step sequencer MIDI stage (Aquanode StepSeq)."""
        sq = StepSeq(
            pitches=pitches,
            velocities=velocities,
            step_beats=step_beats,
            bars=bars,
            beats_per_bar=beats_per_bar,
            gate=gate,
            swing=swing,
            merge=merge,
        )
        params: dict[str, Any] = {
            "pitches": list(sq.pitches),
            "velocities": list(sq.velocities) if sq.velocities is not None else None,
            "step_beats": float(sq.step_beats),
            "bars": float(sq.bars),
            "beats_per_bar": float(sq.beats_per_bar),
            "gate": float(sq.gate),
            "swing": float(sq.swing),
            "merge": bool(sq.merge),
        }

        def _fn(
            notes: list[NoteEvent],
            *,
            pitches: Sequence[int | None],
            velocities: Sequence[int] | None,
            step_beats: float,
            bars: float,
            beats_per_bar: float,
            gate: float,
            swing: float,
            merge: bool,
            seed: int = 0,
        ) -> list[NoteEvent]:
            _ = seed
            return step_seq(
                notes,
                pitches=pitches,
                velocities=velocities,
                step_beats=step_beats,
                bars=bars,
                beats_per_bar=beats_per_bar,
                gate=gate,
                swing=swing,
                merge=merge,
            )

        return self._add_builtin(_fn, "step_seq", params, enabled=enabled, name=name)

    def _add_downspout_stage(
        self,
        stage_name: str,
        cls_name: str,
        params: dict[str, Any],
        *,
        enabled: bool = True,
        name: str | None = None,
        seed: int | None = None,
    ) -> MidiFXChain:
        """Internal helper delegating a Downspout MIDI stage to ``vibewhl.core.downspout_midi``."""

        has_seed_param = "seed" in params
        clean_params = {k: v for k, v in params.items() if k != "seed"}
        stage_seed = (
            seed
            if seed is not None
            else (int(params["seed"]) if has_seed_param else None)
        )

        def _fn(notes: list[NoteEvent], **kwargs: Any) -> list[NoteEvent]:
            from vibewhl.core import downspout_midi as _dm

            cls = getattr(_dm, cls_name)
            call_kwargs = {k: v for k, v in kwargs.items() if k != "seed"}
            if has_seed_param:
                call_kwargs["seed"] = kwargs.get("seed", params["seed"])
            return list(cls(**call_kwargs).process_notes(notes))

        return self._add_builtin(
            _fn, stage_name, clean_params, enabled=enabled, name=name, seed=stage_seed
        )

    def arpgen(
        self,
        *,
        pattern: str = "up",
        octaves: Annotated[int, Param(min=1, max=4)] = 2,
        step_beats: Annotated[float, Param(min=0.0625, max=2.0, unit="beats")] = 0.25,
        gate: Annotated[float, Param(min=0.05, max=1.0)] = 0.8,
        swing: Annotated[float, Param(min=0.0, max=0.5)] = 0.0,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Multi-pattern arpeggiator with octave/direction/gate/swing (Downspout Arpgen)."""
        return self._add_downspout_stage(
            "arpgen",
            "ArpgenMidi",
            {
                "pattern": pattern,
                "octaves": int(octaves),
                "step_beats": float(step_beats),
                "gate": float(gate),
                "swing": float(swing),
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def bassgen(
        self,
        *,
        root: int | str = "C",
        scale: str = "minor",
        style: str = "house",
        bars: Annotated[float, Param(min=0.25, max=16.0, unit="bars")] = 2.0,
        step_beats: Annotated[float, Param(min=0.0625, max=2.0, unit="beats")] = 0.25,
        density: Annotated[float, Param(min=0.05, max=1.0)] = 0.55,
        octave: Annotated[int, Param(min=0, max=5)] = 2,
        merge: bool = False,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Style/scale-aware generative bassline MIDI generator (Downspout Bassgen)."""
        return self._add_downspout_stage(
            "bassgen",
            "BassgenMidi",
            {
                "root": root,
                "scale": scale,
                "style": style,
                "bars": float(bars),
                "step_beats": float(step_beats),
                "density": float(density),
                "octave": int(octave),
                "merge": bool(merge),
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def cadence(
        self,
        *,
        root: int | str = "C",
        scale: str = "major",
        cadence: str = "ii_v_i",
        chord_beats: Annotated[float, Param(min=0.25, max=8.0, unit="beats")] = 2.0,
        voicing_size: Annotated[int, Param(min=3, max=6)] = 4,
        merge: bool = False,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Functional harmony / chord-progression cadence generator (Downspout Cadence)."""
        return self._add_downspout_stage(
            "cadence",
            "CadenceMidi",
            {
                "root": root,
                "scale": scale,
                "cadence": cadence,
                "chord_beats": float(chord_beats),
                "voicing_size": int(voicing_size),
                "merge": bool(merge),
            },
            enabled=enabled,
            name=name,
        )

    def conductor(
        self,
        *,
        curve: str = "arch",
        phrase_beats: Annotated[float, Param(min=0.5, max=32.0, unit="beats")] = 8.0,
        dynamic_depth: Annotated[float, Param(min=0.0, max=0.85)] = 0.35,
        rubato_beats: Annotated[float, Param(min=0.0, max=0.25, unit="beats")] = 0.04,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Macro phrasing, velocity arc, and rubato dynamics conductor (Downspout Conductor)."""
        return self._add_downspout_stage(
            "conductor",
            "ConductorMidi",
            {
                "curve": curve,
                "phrase_beats": float(phrase_beats),
                "dynamic_depth": float(dynamic_depth),
                "rubato_beats": float(rubato_beats),
            },
            enabled=enabled,
            name=name,
        )

    def counterpointer(
        self,
        *,
        root: int | str = "C",
        scale: str = "major",
        species: Annotated[int, Param(min=1, max=4)] = 1,
        above: bool = True,
        merge: bool = True,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Species counterpoint melodic line generator (Downspout Counterpointer)."""
        return self._add_downspout_stage(
            "counterpointer",
            "CounterpointerMidi",
            {
                "root": root,
                "scale": scale,
                "species": int(species),
                "above": bool(above),
                "merge": bool(merge),
            },
            enabled=enabled,
            name=name,
        )

    def drift(
        self,
        *,
        pitch_drift: Annotated[float, Param(min=0.0, max=1.0)] = 0.25,
        timing_drift_beats: Annotated[
            float, Param(min=0.0, max=0.25, unit="beats")
        ] = 0.03,
        velocity_drift: Annotated[float, Param(min=0.0, max=48.0)] = 10.0,
        root: int | str = "C",
        scale: str = "minor",
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Slow stochastic pitch/timing/velocity evolutionary drift (Downspout Drift)."""
        return self._add_downspout_stage(
            "drift",
            "DriftMidi",
            {
                "pitch_drift": float(pitch_drift),
                "timing_drift_beats": float(timing_drift_beats),
                "velocity_drift": float(velocity_drift),
                "root": root,
                "scale": scale,
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def drumgen(
        self,
        *,
        style: str = "house",
        bars: Annotated[float, Param(min=0.25, max=16.0, unit="bars")] = 2.0,
        density: Annotated[float, Param(min=0.1, max=1.0)] = 0.65,
        swing: Annotated[float, Param(min=0.0, max=0.5)] = 0.0,
        merge: bool = False,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Multi-kit generative drum pattern MIDI generator (Downspout Drumgen)."""
        return self._add_downspout_stage(
            "drumgen",
            "DrumgenMidi",
            {
                "style": style,
                "bars": float(bars),
                "density": float(density),
                "swing": float(swing),
                "merge": bool(merge),
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def ghost(
        self,
        *,
        probability: Annotated[float, Param(min=0.0, max=1.0)] = 0.45,
        velocity_scale: Annotated[float, Param(min=0.1, max=0.9)] = 0.42,
        offset_beats: Annotated[float, Param(min=-0.5, max=0.5, unit="beats")] = -0.125,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Subtle syncopated ghost-note and grace-note injector (Downspout Ghost)."""
        return self._add_downspout_stage(
            "ghost",
            "GhostMidi",
            {
                "probability": float(probability),
                "velocity_scale": float(velocity_scale),
                "offset_beats": float(offset_beats),
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def harmonic_atlas(
        self,
        *,
        root_midi: Annotated[int, Param(min=24, max=96)] = 60,
        minor: bool = False,
        path: str = "PLRPRL",
        chord_beats: Annotated[float, Param(min=0.25, max=8.0, unit="beats")] = 2.0,
        merge: bool = False,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Tonnetz / Neo-Riemannian harmonic lattice navigator (Downspout Harmonic Atlas)."""
        return self._add_downspout_stage(
            "harmonic_atlas",
            "HarmonicAtlasMidi",
            {
                "root_midi": int(root_midi),
                "minor": bool(minor),
                "path": path,
                "chord_beats": float(chord_beats),
                "merge": bool(merge),
            },
            enabled=enabled,
            name=name,
        )

    def lifeform(
        self,
        *,
        rows: Annotated[int, Param(min=4, max=16)] = 8,
        cols: Annotated[int, Param(min=4, max=16)] = 8,
        steps: Annotated[int, Param(min=1, max=128)] = 16,
        step_beats: Annotated[float, Param(min=0.0625, max=2.0, unit="beats")] = 0.25,
        root: int | str = "C",
        scale: str = "pentatonic_minor",
        density: Annotated[float, Param(min=0.05, max=0.9)] = 0.35,
        merge: bool = False,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Conway's Game of Life cellular-automaton step sequencer (Downspout Lifeform)."""
        return self._add_downspout_stage(
            "lifeform",
            "LifeformMidi",
            {
                "rows": int(rows),
                "cols": int(cols),
                "steps": int(steps),
                "step_beats": float(step_beats),
                "root": root,
                "scale": scale,
                "density": float(density),
                "merge": bool(merge),
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def markov(
        self,
        *,
        steps: Annotated[int, Param(min=1, max=256)] = 16,
        step_beats: Annotated[float, Param(min=0.0625, max=2.0, unit="beats")] = 0.25,
        root: int | str = "C",
        scale: str = "minor",
        temperature: Annotated[float, Param(min=0.1, max=4.0)] = 1.0,
        merge: bool = False,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Transition-matrix Markov chain melody/rhythm generator (Downspout Markov)."""
        return self._add_downspout_stage(
            "markov",
            "MarkovMidi",
            {
                "steps": int(steps),
                "step_beats": float(step_beats),
                "root": root,
                "scale": scale,
                "temperature": float(temperature),
                "merge": bool(merge),
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def melevolve(
        self,
        *,
        generations: Annotated[int, Param(min=1, max=32)] = 4,
        mutation_rate: Annotated[float, Param(min=0.0, max=1.0)] = 0.25,
        root: int | str = "C",
        scale: str = "minor",
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Genetic-algorithm / evolutionary melody mutator (Downspout Melevolve)."""
        return self._add_downspout_stage(
            "melevolve",
            "MelevolveMidi",
            {
                "generations": int(generations),
                "mutation_rate": float(mutation_rate),
                "root": root,
                "scale": scale,
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def melgen(
        self,
        *,
        root: int | str = "C",
        scale: str = "minor",
        contour: str = "arch",
        bars: Annotated[float, Param(min=0.25, max=16.0, unit="bars")] = 2.0,
        step_beats: Annotated[float, Param(min=0.0625, max=2.0, unit="beats")] = 0.5,
        density: Annotated[float, Param(min=0.1, max=1.0)] = 0.75,
        merge: bool = False,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Contour-driven generative melody composer (Downspout Melgen)."""
        return self._add_downspout_stage(
            "melgen",
            "MelgenMidi",
            {
                "root": root,
                "scale": scale,
                "contour": contour,
                "bars": float(bars),
                "step_beats": float(step_beats),
                "density": float(density),
                "merge": bool(merge),
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def mnemosyne(
        self,
        *,
        motif_length: Annotated[int, Param(min=1, max=32)] = 4,
        repeats: Annotated[int, Param(min=1, max=16)] = 2,
        variation: str = "transpose",
        transpose_semitones: Annotated[int, Param(min=-24, max=24)] = 2,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Motif memory / thematic recall and variation processor (Downspout Mnemosyne)."""
        return self._add_downspout_stage(
            "mnemosyne",
            "MnemosyneMidi",
            {
                "motif_length": int(motif_length),
                "repeats": int(repeats),
                "variation": variation,
                "transpose_semitones": int(transpose_semitones),
            },
            enabled=enabled,
            name=name,
        )

    def oracle(
        self,
        *,
        continuation_steps: Annotated[int, Param(min=1, max=128)] = 8,
        jump_probability: Annotated[float, Param(min=0.0, max=1.0)] = 0.35,
        step_beats: Annotated[float, Param(min=0.0625, max=2.0, unit="beats")] = 0.5,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Factor-oracle improvisational continuation MIDI generator (Downspout Oracle)."""
        return self._add_downspout_stage(
            "oracle",
            "OracleMidi",
            {
                "continuation_steps": int(continuation_steps),
                "jump_probability": float(jump_probability),
                "step_beats": float(step_beats),
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def padseq(
        self,
        *,
        root: int | str = "C",
        scale: str = "minor",
        degrees: Sequence[int] = (0, 5, 3, 4),
        chord_beats: Annotated[float, Param(min=0.5, max=16.0, unit="beats")] = 4.0,
        voices: Annotated[int, Param(min=2, max=6)] = 4,
        merge: bool = False,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Evolving chord-pad step sequencer with voice-leading (Downspout Padseq)."""
        return self._add_downspout_stage(
            "padseq",
            "PadseqMidi",
            {
                "root": root,
                "scale": scale,
                "degrees": list(degrees),
                "chord_beats": float(chord_beats),
                "voices": int(voices),
                "merge": bool(merge),
            },
            enabled=enabled,
            name=name,
        )

    def polymeter(
        self,
        *,
        lane_steps: Sequence[int] = (5, 7, 11),
        lane_pulses: Sequence[int] = (3, 4, 5),
        lane_pitches: Sequence[int] = (60, 64, 67),
        step_beats: Annotated[float, Param(min=0.0625, max=2.0, unit="beats")] = 0.25,
        bars: Annotated[float, Param(min=0.25, max=16.0, unit="bars")] = 2.0,
        merge: bool = False,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Multi-lane Euclidean / polymetric polyrhythm generator (Downspout Polymeter)."""
        return self._add_downspout_stage(
            "polymeter",
            "PolymeterMidi",
            {
                "lane_steps": list(lane_steps),
                "lane_pulses": list(lane_pulses),
                "lane_pitches": list(lane_pitches),
                "step_beats": float(step_beats),
                "bars": float(bars),
                "merge": bool(merge),
            },
            enabled=enabled,
            name=name,
        )

    def sprout(
        self,
        *,
        axiom: str = "A",
        iterations: Annotated[int, Param(min=1, max=7)] = 4,
        root: int | str = "C",
        scale: str = "pentatonic_major",
        step_beats: Annotated[float, Param(min=0.0625, max=2.0, unit="beats")] = 0.25,
        merge: bool = False,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """L-system Lindenmayer grammar fractal melody/rhythm generator (Downspout Sprout)."""
        return self._add_downspout_stage(
            "sprout",
            "SproutMidi",
            {
                "axiom": axiom,
                "iterations": int(iterations),
                "root": root,
                "scale": scale,
                "step_beats": float(step_beats),
                "merge": bool(merge),
            },
            enabled=enabled,
            name=name,
        )

    def worms(
        self,
        *,
        worms: Annotated[int, Param(min=1, max=6)] = 2,
        steps: Annotated[int, Param(min=1, max=128)] = 16,
        step_beats: Annotated[float, Param(min=0.0625, max=2.0, unit="beats")] = 0.25,
        root: int | str = "C",
        scale: str = "dorian",
        curvature: Annotated[float, Param(min=0.05, max=1.5)] = 0.45,
        merge: bool = False,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """2D pitch-time worm trajectory MIDI generator (Downspout Worms / ToneWorm)."""
        return self._add_downspout_stage(
            "worms",
            "WormsMidi",
            {
                "worms": int(worms),
                "steps": int(steps),
                "step_beats": float(step_beats),
                "root": root,
                "scale": scale,
                "curvature": float(curvature),
                "merge": bool(merge),
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def xoxolo(
        self,
        *,
        steps: Annotated[int, Param(min=1, max=64)] = 16,
        step_beats: Annotated[float, Param(min=0.0625, max=2.0, unit="beats")] = 0.25,
        probability: Annotated[float, Param(min=0.0, max=1.0)] = 0.9,
        ratchet_count: Annotated[int, Param(min=2, max=6)] = 3,
        swing: Annotated[float, Param(min=0.0, max=0.5)] = 0.0,
        merge: bool = False,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """x0x-style multi-lane accent/ratchet/probability step sequencer (Downspout Xoxolo)."""
        return self._add_downspout_stage(
            "xoxolo",
            "XoxoloMidi",
            {
                "steps": int(steps),
                "step_beats": float(step_beats),
                "probability": float(probability),
                "ratchet_count": int(ratchet_count),
                "swing": float(swing),
                "merge": bool(merge),
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def gater(
        self,
        *,
        even_channel: Annotated[int, Param(min=0, max=15)] = 0,
        odd_channel: Annotated[int, Param(min=0, max=15)] = 1,
        mode: str = "index",
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """MIDI-controlled stereo/channel note router splitting even vs odd notes (Downspout Gater)."""
        return self._add_downspout_stage(
            "gater",
            "GaterMidi",
            {
                "even_channel": int(even_channel),
                "odd_channel": int(odd_channel),
                "mode": mode,
            },
            enabled=enabled,
            name=name,
        )

    def gremlin_driver(
        self,
        *,
        chaos: Annotated[float, Param(min=0.0, max=1.0)] = 0.6,
        jitter_semitones: Annotated[int, Param(min=0, max=12)] = 2,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Chaotic/glitch modulation & parameter-jitter driver (Downspout Gremlin Driver)."""
        return self._add_downspout_stage(
            "gremlin_driver",
            "GremlinDriverMidi",
            {
                "chaos": float(chaos),
                "jitter_semitones": int(jitter_semitones),
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def ground(
        self,
        *,
        window_beats: Annotated[float, Param(min=0.125, max=8.0, unit="beats")] = 1.0,
        octave_shift: Annotated[int, Param(min=-3, max=1)] = -1,
        keep_input: bool = True,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Bass-root / pedal-tone extractor & harmonic grounding processor (Downspout Ground)."""
        return self._add_downspout_stage(
            "ground",
            "GroundMidi",
            {
                "window_beats": float(window_beats),
                "octave_shift": int(octave_shift),
                "keep_input": bool(keep_input),
            },
            enabled=enabled,
            name=name,
        )

    def m_mix(
        self,
        *,
        keep_probability: Annotated[float, Param(min=0.0, max=1.0)] = 0.75,
        velocity_balance: Annotated[float, Param(min=0.1, max=2.0)] = 1.0,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Probabilistic / weighted MIDI stream mixer & merger (Downspout M-Mix)."""
        return self._add_downspout_stage(
            "m_mix",
            "MMixMidi",
            {
                "keep_probability": float(keep_probability),
                "velocity_balance": float(velocity_balance),
                "seed": int(seed),
            },
            enabled=enabled,
            name=name,
            seed=seed,
        )

    def mixgen(
        self,
        *,
        shape: str = "arch",
        bars: Annotated[float, Param(min=0.25, max=32.0, unit="bars")] = 4.0,
        min_value: Annotated[int, Param(min=0, max=127)] = 32,
        max_value: Annotated[int, Param(min=0, max=127)] = 120,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Automated macro mix/dynamics curve generator across song sections (Downspout Mixgen)."""
        return self._add_downspout_stage(
            "mixgen",
            "MixgenMidi",
            {
                "shape": shape,
                "bars": float(bars),
                "min_value": int(min_value),
                "max_value": int(max_value),
            },
            enabled=enabled,
            name=name,
        )

    def retune(
        self,
        *,
        system: str = "just",
        edo: Annotated[int, Param(min=5, max=72)] = 19,
        root_midi: Annotated[int, Param(min=0, max=127)] = 60,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Microtonal / Scala / JI / EDO pitch-bend retuner (Downspout Retune)."""
        return self._add_downspout_stage(
            "retune",
            "RetuneMidi",
            {"system": system, "edo": int(edo), "root_midi": int(root_midi)},
            enabled=enabled,
            name=name,
        )

    def sidecar(
        self,
        *,
        mode: str = "thirds",
        root: int | str = "C",
        scale: str = "minor",
        delay_beats: Annotated[float, Param(min=0.0, max=4.0, unit="beats")] = 0.0,
        velocity_scale: Annotated[float, Param(min=0.1, max=1.2)] = 0.78,
        keep_input: bool = True,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """Companion harmony / counter-melody follower track generator (Downspout Sidecar)."""
        return self._add_downspout_stage(
            "sidecar",
            "SidecarMidi",
            {
                "mode": mode,
                "root": root,
                "scale": scale,
                "delay_beats": float(delay_beats),
                "velocity_scale": float(velocity_scale),
                "keep_input": bool(keep_input),
            },
            enabled=enabled,
            name=name,
        )

    def t0x1c(
        self,
        *,
        mode: str = "chord",
        root: Annotated[int, Param(min=0, max=127)] = 60,
        scale: str = "minor",
        steps: Annotated[int, Param(min=1, max=64)] = 16,
        hits: Annotated[int, Param(min=1, max=64)] = 7,
        rotate: Annotated[int, Param(min=-64, max=64)] = 0,
        step_div: str = "1/16",
        chord_type: str = "auto3",
        progression: str = "i_vi_iv_v",
        drum_style: str = "techno",
        density: Annotated[float, Param(min=0.0, max=1.0)] = 0.65,
        ratchet: Annotated[int, Param(min=1, max=8)] = 1,
        accumulator: Annotated[int, Param(min=-12, max=12)] = 0,
        mutate_amount: Annotated[float, Param(min=0.0, max=1.0)] = 0.0,
        gate: Annotated[float, Param(min=0.05, max=1.0)] = 0.75,
        velocity: Annotated[int, Param(min=1, max=127)] = 96,
        channel: Annotated[int, Param(min=0, max=15)] = 0,
        bars: Annotated[int, Param(min=1, max=32)] = 2,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 0,
        enabled: bool = True,
        name: str | None = None,
    ) -> MidiFXChain:
        """OXI-One-inspired chord/step/generative MIDI sequencer (SWTD T0X1C)."""

        params: dict[str, Any] = {
            "mode": mode,
            "root": int(root),
            "scale": scale,
            "steps": int(steps),
            "hits": int(hits),
            "rotate": int(rotate),
            "step_div": step_div,
            "chord_type": chord_type,
            "progression": progression,
            "drum_style": drum_style,
            "density": float(density),
            "ratchet": int(ratchet),
            "accumulator": int(accumulator),
            "mutate_amount": float(mutate_amount),
            "gate": float(gate),
            "velocity": int(velocity),
            "channel": int(channel),
            "bars": int(bars),
        }

        def _fn(notes: list[NoteEvent], **kwargs: Any) -> list[NoteEvent]:
            from vibewhl.core.swtd_control import T0x1cSequencer

            call_kwargs = dict(kwargs)
            call_kwargs.setdefault("seed", int(seed))
            return T0x1cSequencer(**call_kwargs).process(notes)

        return self._add_builtin(
            _fn,
            "t0x1c",
            params,
            enabled=enabled,
            name=name,
            seed=int(seed),
        )


# ------------------------------------------------------------------ NoteAdder MIDI FX


_VALID_NOTE_ADDER_MODES: tuple[str, ...] = ("scale", "manual", "cluster")
_VALID_NOTE_ADDER_ANIMATE_MODES: tuple[str, ...] = ("up", "down", "spread", "random")


def _scale_degree_pitch(
    root_pitch: int,
    degree_step: int,
    pitch_classes: tuple[int, ...],
) -> int:
    """Shift ``root_pitch`` by ``degree_step`` diatonic steps within ``pitch_classes``."""
    scale_notes = [p for p in range(128) if (p % 12) in pitch_classes]
    if not scale_notes:
        return _clamp_pitch(root_pitch + degree_step)
    base_idx = min(
        range(len(scale_notes)),
        key=lambda i: (abs(scale_notes[i] - root_pitch), scale_notes[i]),
    )
    target_idx = max(0, min(len(scale_notes) - 1, base_idx + int(degree_step)))
    return scale_notes[target_idx]


class NoteAdder:
    """Aquanode-inspired MIDI chord/cluster expander supporting ``scale``, ``manual``, and ``cluster`` modes.

    Expands incoming :class:`NoteEvent` streams into diatonic voicings, manual interval
    stacks, or dense tone clusters with optional arpeggiation/animation timing,
    per-voice velocity decay, and deterministic humanization.
    """

    def __init__(
        self,
        *,
        mode: Literal["scale", "manual", "cluster"] = "scale",
        key: Key | str = "C",
        scale_mode: str = "minor",
        intervals: Sequence[int] | None = None,
        cluster_size: int = 4,
        cluster_spread: int = 2,
        animate_beats: float = 0.0,
        animate_mode: Literal["up", "down", "spread", "random"] = "up",
        velocity_decay: float = 0.9,
        humanize_beats: float = 0.0,
        humanize_velocity: int = 0,
        include_root: bool = True,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
    ) -> None:
        m = str(mode).strip().lower()
        if m not in _VALID_NOTE_ADDER_MODES:
            valid = ", ".join(_VALID_NOTE_ADDER_MODES)
            raise ParameterValidationError(
                f"NoteAdder mode must be one of ({valid}), got {mode!r}"
            )
        am = str(animate_mode).strip().lower()
        if am not in _VALID_NOTE_ADDER_ANIMATE_MODES:
            valid_am = ", ".join(_VALID_NOTE_ADDER_ANIMATE_MODES)
            raise ParameterValidationError(
                f"NoteAdder animate_mode must be one of ({valid_am}), got {animate_mode!r}"
            )
        if not math.isfinite(float(animate_beats)) or float(animate_beats) < 0.0:
            raise ParameterValidationError(
                f"NoteAdder animate_beats must be finite and >= 0, got {animate_beats!r}"
            )
        if not math.isfinite(float(humanize_beats)) or float(humanize_beats) < 0.0:
            raise ParameterValidationError(
                f"NoteAdder humanize_beats must be finite and >= 0, got {humanize_beats!r}"
            )
        if int(cluster_size) < 1:
            raise ParameterValidationError(
                f"NoteAdder cluster_size must be >= 1, got {cluster_size!r}"
            )
        if int(cluster_spread) < 1:
            raise ParameterValidationError(
                f"NoteAdder cluster_spread must be >= 1, got {cluster_spread!r}"
            )

        self.mode: Literal["scale", "manual", "cluster"] = m  # type: ignore[assignment]
        self.key: Key = _resolve_key(key, scale_mode)
        self.scale_mode: str = self.key.mode
        self.intervals: tuple[int, ...] | None = (
            tuple(int(i) for i in intervals) if intervals is not None else None
        )
        self.cluster_size: int = int(cluster_size)
        self.cluster_spread: int = int(cluster_spread)
        self.animate_beats: float = float(animate_beats)
        self.animate_mode: Literal["up", "down", "spread", "random"] = am  # type: ignore[assignment]
        self.velocity_decay: float = float(np.clip(velocity_decay, 0.1, 1.0))
        self.humanize_beats: float = float(humanize_beats)
        self.humanize_velocity: int = max(0, int(humanize_velocity))
        self.include_root: bool = bool(include_root)
        self.seed: int = int(seed)

    def _expand_pitches(self, root_pitch: int) -> list[int]:
        if self.mode == "manual":
            offsets = self.intervals if self.intervals is not None else (0, 4, 7)
            pitches = [_clamp_pitch(root_pitch + off) for off in offsets]
            if self.include_root and root_pitch not in pitches:
                pitches.insert(0, _clamp_pitch(root_pitch))
            return list(dict.fromkeys(pitches))

        if self.mode == "cluster":
            pitches = [_clamp_pitch(root_pitch)] if self.include_root else []
            step = 1
            while len(pitches) < self.cluster_size:
                up = _clamp_pitch(root_pitch + step * self.cluster_spread)
                if up not in pitches:
                    pitches.append(up)
                if len(pitches) >= self.cluster_size:
                    break
                dn = _clamp_pitch(root_pitch - step * self.cluster_spread)
                if dn not in pitches:
                    pitches.append(dn)
                step += 1
                if step > 24:
                    break
            return sorted(pitches)

        # mode == "scale"
        degree_steps = self.intervals if self.intervals is not None else (0, 2, 4)
        pcs = self.key.pitch_classes
        pitches = [_scale_degree_pitch(root_pitch, deg, pcs) for deg in degree_steps]
        if self.include_root:
            snapped = _scale_degree_pitch(root_pitch, 0, pcs)
            if snapped not in pitches:
                pitches.insert(0, snapped)
        return list(dict.fromkeys(pitches))

    def process_notes(
        self,
        notes: Sequence[NoteEvent],
        *,
        seed: int | None = None,
    ) -> list[NoteEvent]:
        """Expand ``notes`` into chords/clusters without mutating inputs."""
        clean = _sanitize_notes(notes)
        if not clean:
            return []
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        out: list[NoteEvent] = []

        for n in clean:
            pitches = self._expand_pitches(int(n.pitch))
            if self.animate_mode == "down":
                ordered = list(reversed(pitches))
            elif self.animate_mode == "spread":
                # Center-outward ordering
                mid = len(pitches) // 2
                ordered = sorted(pitches, key=lambda p: abs(p - pitches[mid]))
            elif self.animate_mode == "random":
                perm = rng.permutation(len(pitches))
                ordered = [pitches[int(i)] for i in perm]
            else:
                ordered = pitches

            for voice_idx, pitch in enumerate(ordered):
                t_off = float(voice_idx) * self.animate_beats
                if self.humanize_beats > 0.0:
                    t_off += float(
                        rng.uniform(-self.humanize_beats, self.humanize_beats)
                    )
                start_beat = max(0.0, float(n.start_beat) + t_off)
                dur = max(0.01, float(n.duration_beats) - max(0.0, t_off * 0.5))
                vel_f = float(n.velocity) * (self.velocity_decay**voice_idx)
                if self.humanize_velocity > 0:
                    vel_f += float(
                        rng.integers(
                            -self.humanize_velocity, self.humanize_velocity + 1
                        )
                    )
                out.append(
                    n.model_copy(
                        deep=True,
                        update={
                            "pitch": _clamp_pitch(pitch),
                            "start_beat": start_beat,
                            "duration_beats": dur,
                            "velocity": _clamp_velocity(vel_f),
                        },
                    )
                )
        out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        return out

    def process(
        self,
        notes: Sequence[NoteEvent],
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        *,
        seed: int | None = None,
    ) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
        """Process a full MIDI stream tuple ``(notes, cc_events, pitch_bends)``."""
        return (
            self.process_notes(notes, seed=seed),
            _copy_cc(cc_events),
            _copy_bends(pitch_bends),
        )

    def __call__(
        self,
        notes: Sequence[NoteEvent],
        *,
        seed: int | None = None,
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


def note_adder(
    notes: Sequence[NoteEvent],
    *,
    mode: Literal["scale", "manual", "cluster"] = "scale",
    key: Key | str = "C",
    scale_mode: str = "minor",
    intervals: Sequence[int] | None = None,
    cluster_size: int = 4,
    cluster_spread: int = 2,
    animate_beats: float = 0.0,
    animate_mode: Literal["up", "down", "spread", "random"] = "up",
    velocity_decay: float = 0.9,
    humanize_beats: float = 0.0,
    humanize_velocity: int = 0,
    include_root: bool = True,
    seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
) -> list[NoteEvent]:
    """Expand ``notes`` into chords or clusters using :class:`NoteAdder`."""
    return NoteAdder(
        mode=mode,
        key=key,
        scale_mode=scale_mode,
        intervals=intervals,
        cluster_size=cluster_size,
        cluster_spread=cluster_spread,
        animate_beats=animate_beats,
        animate_mode=animate_mode,
        velocity_decay=velocity_decay,
        humanize_beats=humanize_beats,
        humanize_velocity=humanize_velocity,
        include_root=include_root,
        seed=seed,
    ).process_notes(notes)


# ------------------------------------------------------------------ Wave 2 Aquanode MIDI FX Suite


class MidiBloom:
    """Organic expanding harmonic/arpeggiated note blooms."""

    def __init__(
        self,
        *,
        bloom_voices: int = 5,
        spread_beats: float = 0.5,
        key: Key | str = "C",
        scale_mode: str = "minor",
        octave_span: int = 2,
        velocity_curve: float = 0.85,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
    ) -> None:
        if int(bloom_voices) < 1:
            raise ParameterValidationError(
                f"MidiBloom bloom_voices must be >= 1, got {bloom_voices!r}"
            )
        if float(spread_beats) <= 0.0:
            raise ParameterValidationError(
                f"MidiBloom spread_beats must be > 0, got {spread_beats!r}"
            )
        self.bloom_voices: int = int(bloom_voices)
        self.spread_beats: float = float(spread_beats)
        self.key: Key = _resolve_key(key, scale_mode)
        self.scale_mode: str = self.key.mode
        self.octave_span: int = max(1, int(octave_span))
        self.velocity_curve: float = float(np.clip(velocity_curve, 0.2, 1.0))
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        clean = _sanitize_notes(notes)
        if not clean:
            return []
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        pcs = self.key.pitch_classes
        out: list[NoteEvent] = []
        for n in clean:
            for v in range(self.bloom_voices):
                # Golden-ratio / organic expanding degree offsets
                deg = v * 2 + (1 if (v % 2 == 1 and rng.random() > 0.4) else 0)
                deg = min(deg, 7 * self.octave_span)
                p = _scale_degree_pitch(int(n.pitch), deg, pcs)
                frac = float(v) / max(1.0, float(self.bloom_voices - 1))
                t_off = self.spread_beats * (frac**1.35)
                vel = _clamp_velocity(float(n.velocity) * (self.velocity_curve**v))
                dur = max(0.05, float(n.duration_beats) * (1.0 - 0.35 * frac))
                out.append(
                    n.model_copy(
                        deep=True,
                        update={
                            "pitch": _clamp_pitch(p),
                            "start_beat": float(n.start_beat) + t_off,
                            "duration_beats": dur,
                            "velocity": vel,
                        },
                    )
                )
        out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        return out

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


def midi_bloom(
    notes: Sequence[NoteEvent],
    *,
    bloom_voices: int = 5,
    spread_beats: float = 0.5,
    key: Key | str = "C",
    scale_mode: str = "minor",
    octave_span: int = 2,
    velocity_curve: float = 0.85,
    seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
) -> list[NoteEvent]:
    return MidiBloom(
        bloom_voices=bloom_voices,
        spread_beats=spread_beats,
        key=key,
        scale_mode=scale_mode,
        octave_span=octave_span,
        velocity_curve=velocity_curve,
        seed=seed,
    ).process_notes(notes)


class MidiRain:
    """Stochastic rainfall note generator constrained to scale and density."""

    def __init__(
        self,
        *,
        density: float = 4.0,
        bars: float = 2.0,
        beats_per_bar: float = 4.0,
        key: Key | str = "C",
        scale_mode: str = "minor",
        low_pitch: int = 48,
        high_pitch: int = 84,
        min_velocity: int = 45,
        max_velocity: int = 105,
        note_beats: float = 0.25,
        merge: bool = True,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
    ) -> None:
        if float(density) <= 0.0:
            raise ParameterValidationError(
                f"MidiRain density must be > 0, got {density!r}"
            )
        self.density: float = float(density)
        self.bars: float = max(0.25, float(bars))
        self.beats_per_bar: float = max(1.0, float(beats_per_bar))
        self.key: Key = _resolve_key(key, scale_mode)
        self.scale_mode: str = self.key.mode
        lo = _clamp_pitch(low_pitch)
        hi = _clamp_pitch(high_pitch)
        self.low_pitch: int = min(lo, hi)
        self.high_pitch: int = max(lo, hi)
        self.min_velocity: int = _clamp_velocity(min_velocity)
        self.max_velocity: int = max(self.min_velocity, _clamp_velocity(max_velocity))
        self.note_beats: float = max(0.02, float(note_beats))
        self.merge: bool = bool(merge)
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        total_beats = self.bars * self.beats_per_bar
        n_drops = max(1, round(self.density * total_beats))
        pcs = self.key.pitch_classes
        pool = [
            p for p in range(self.low_pitch, self.high_pitch + 1) if (p % 12) in pcs
        ]
        if not pool:
            pool = [self.low_pitch]
        generated: list[NoteEvent] = []
        times = np.sort(rng.uniform(0.0, total_beats, size=n_drops))
        for t in times:
            p = int(pool[int(rng.integers(0, len(pool)))])
            vel = int(rng.integers(self.min_velocity, self.max_velocity + 1))
            dur = min(
                self.note_beats * float(rng.uniform(0.6, 1.4)), total_beats - float(t)
            )
            if dur > 0.01:
                generated.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=float(t),
                        duration_beats=float(dur),
                        velocity=vel,
                    )
                )
        if self.merge:
            return _sanitize_notes([n.model_copy(deep=True) for n in notes] + generated)
        return _sanitize_notes(generated)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


def midi_rain(
    notes: Sequence[NoteEvent],
    *,
    density: float = 4.0,
    bars: float = 2.0,
    beats_per_bar: float = 4.0,
    key: Key | str = "C",
    scale_mode: str = "minor",
    low_pitch: int = 48,
    high_pitch: int = 84,
    min_velocity: int = 45,
    max_velocity: int = 105,
    note_beats: float = 0.25,
    merge: bool = True,
    seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
) -> list[NoteEvent]:
    return MidiRain(
        density=density,
        bars=bars,
        beats_per_bar=beats_per_bar,
        key=key,
        scale_mode=scale_mode,
        low_pitch=low_pitch,
        high_pitch=high_pitch,
        min_velocity=min_velocity,
        max_velocity=max_velocity,
        note_beats=note_beats,
        merge=merge,
        seed=seed,
    ).process_notes(notes)


class MidiStamp:
    """Rhythmic pattern stamper that slices/retriggers incoming pitches onto a step grid."""

    def __init__(
        self,
        *,
        pattern: Sequence[int | float] | str = "X..x..x.X.x...x.",
        step_beats: float = 0.25,
        gate: float = 0.75,
        accent_boost: float = 1.18,
    ) -> None:
        grid: list[int] = []
        if isinstance(pattern, str):
            for ch_sym in pattern:
                if ch_sym in ("X", "2", "!"):
                    grid.append(2)
                elif ch_sym in ("x", "1", "*"):
                    grid.append(1)
                elif ch_sym in (".", "-", "0", "_"):
                    grid.append(0)
        else:
            grid = [int(v) for v in pattern]
        if not grid:
            raise ParameterValidationError("MidiStamp pattern must be non-empty.")
        self.grid: tuple[int, ...] = tuple(grid)
        self.step_beats: float = max(0.03125, float(step_beats))
        self.gate: float = float(np.clip(gate, 0.05, 1.0))
        self.accent_boost: float = float(np.clip(accent_boost, 1.0, 1.5))

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        clean = _sanitize_notes(notes)
        if not clean:
            return []
        out: list[NoteEvent] = []
        n_steps = len(self.grid)
        for n in clean:
            t0 = float(n.start_beat)
            t1 = t0 + float(n.duration_beats)
            step_idx = 0
            cur = t0
            while cur < t1 - 1e-6:
                cell = self.grid[step_idx % n_steps]
                if cell > 0:
                    dur = min(self.step_beats * self.gate, t1 - cur)
                    if dur > 1e-4:
                        vel = _clamp_velocity(
                            float(n.velocity)
                            * (self.accent_boost if cell >= 2 else 1.0)
                        )
                        out.append(
                            n.model_copy(
                                deep=True,
                                update={
                                    "start_beat": cur,
                                    "duration_beats": dur,
                                    "velocity": vel,
                                },
                            )
                        )
                step_idx += 1
                cur = t0 + step_idx * self.step_beats
        out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        return out

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


def midi_stamp(
    notes: Sequence[NoteEvent],
    *,
    pattern: Sequence[int | float] | str = "X..x..x.X.x...x.",
    step_beats: float = 0.25,
    gate: float = 0.75,
    accent_boost: float = 1.18,
) -> list[NoteEvent]:
    return MidiStamp(
        pattern=pattern,
        step_beats=step_beats,
        gate=gate,
        accent_boost=accent_boost,
    ).process_notes(notes)


class NoteRandom:
    """Seeded random pitch, octave, velocity, and probability mutator."""

    def __init__(
        self,
        *,
        pitch_range: int = 5,
        octave_chance: float = 0.15,
        velocity_jitter: int = 14,
        probability: float = 0.9,
        key: Key | str | None = None,
        scale_mode: str = "minor",
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
    ) -> None:
        self.pitch_range: int = max(0, int(pitch_range))
        self.octave_chance: float = float(np.clip(octave_chance, 0.0, 1.0))
        self.velocity_jitter: int = max(0, int(velocity_jitter))
        self.probability: float = float(np.clip(probability, 0.0, 1.0))
        self.key: Key | None = (
            _resolve_key(key, scale_mode) if key is not None else None
        )
        self.scale_mode: str = self.key.mode if self.key is not None else scale_mode
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        clean = _sanitize_notes(notes)
        if not clean:
            return []
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        out: list[NoteEvent] = []
        for n in clean:
            if float(rng.random()) > self.probability:
                continue
            p = int(n.pitch)
            if self.pitch_range > 0:
                p += int(rng.integers(-self.pitch_range, self.pitch_range + 1))
            if float(rng.random()) < self.octave_chance:
                p += 12 if float(rng.random()) < 0.5 else -12
            if self.key is not None:
                p = _scale_degree_pitch(_clamp_pitch(p), 0, self.key.pitch_classes)
            vel = int(n.velocity)
            if self.velocity_jitter > 0:
                vel += int(
                    rng.integers(-self.velocity_jitter, self.velocity_jitter + 1)
                )
            out.append(
                n.model_copy(
                    deep=True,
                    update={
                        "pitch": _clamp_pitch(p),
                        "velocity": _clamp_velocity(vel),
                    },
                )
            )
        return _sanitize_notes(out)

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


def note_random(
    notes: Sequence[NoteEvent],
    *,
    pitch_range: int = 5,
    octave_chance: float = 0.15,
    velocity_jitter: int = 14,
    probability: float = 0.9,
    key: Key | str | None = None,
    scale_mode: str = "minor",
    seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
) -> list[NoteEvent]:
    return NoteRandom(
        pitch_range=pitch_range,
        octave_chance=octave_chance,
        velocity_jitter=velocity_jitter,
        probability=probability,
        key=key,
        scale_mode=scale_mode,
        seed=seed,
    ).process_notes(notes)


class SuperMidi:
    """Multi-lane chord + strum + arpeggiator + echo MIDI transformer."""

    def __init__(
        self,
        *,
        chord_intervals: Sequence[int] = (0, 7, 12),
        strum_beats: float = 0.04,
        echo_repeats: int = 2,
        echo_delay_beats: float = 0.375,
        echo_decay: float = 0.65,
        arp_step_beats: float = 0.0,
        seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
    ) -> None:
        self.chord_intervals: tuple[int, ...] = tuple(
            int(i) for i in chord_intervals
        ) or (0,)
        self.strum_beats: float = max(0.0, float(strum_beats))
        self.echo_repeats: int = max(0, int(echo_repeats))
        self.echo_delay_beats: float = max(0.03125, float(echo_delay_beats))
        self.echo_decay: float = float(np.clip(echo_decay, 0.1, 0.95))
        self.arp_step_beats: float = max(0.0, float(arp_step_beats))
        self.seed: int = int(seed)

    def process_notes(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        clean = _sanitize_notes(notes)
        if not clean:
            return []
        out: list[NoteEvent] = []
        for n in clean:
            step = (
                self.arp_step_beats if self.arp_step_beats > 0.0 else self.strum_beats
            )
            for v_idx, iv in enumerate(self.chord_intervals):
                p = _clamp_pitch(int(n.pitch) + iv)
                base_start = float(n.start_beat) + float(v_idx) * step
                base_dur = (
                    min(self.arp_step_beats * 0.9, float(n.duration_beats))
                    if self.arp_step_beats > 0.0
                    else float(n.duration_beats)
                )
                for rep in range(self.echo_repeats + 1):
                    vel = _clamp_velocity(float(n.velocity) * (self.echo_decay**rep))
                    out.append(
                        n.model_copy(
                            deep=True,
                            update={
                                "pitch": p,
                                "start_beat": base_start + rep * self.echo_delay_beats,
                                "duration_beats": max(0.02, base_dur),
                                "velocity": vel,
                            },
                        )
                    )
        out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        return out

    def __call__(
        self, notes: Sequence[NoteEvent], *, seed: int | None = None
    ) -> list[NoteEvent]:
        return self.process_notes(notes, seed=seed)


def super_midi(
    notes: Sequence[NoteEvent],
    *,
    chord_intervals: Sequence[int] = (0, 7, 12),
    strum_beats: float = 0.04,
    echo_repeats: int = 2,
    echo_delay_beats: float = 0.375,
    echo_decay: float = 0.65,
    arp_step_beats: float = 0.0,
    seed: Annotated[int, Param(min=0, max=2147483647)] = 42,
) -> list[NoteEvent]:
    return SuperMidi(
        chord_intervals=chord_intervals,
        strum_beats=strum_beats,
        echo_repeats=echo_repeats,
        echo_delay_beats=echo_delay_beats,
        echo_decay=echo_decay,
        arp_step_beats=arp_step_beats,
        seed=seed,
    ).process_notes(notes)


class EuclidSeq:
    """Euclidean rhythm sequencer stage using Bjorklund distribution."""

    def __init__(
        self,
        *,
        steps: int = 16,
        pulses: int = 5,
        rotation: int = 0,
        step_beats: float = 0.25,
        bars: float = 1.0,
        beats_per_bar: float = 4.0,
        pitches: Sequence[int] = (60,),
        velocity: int = 100,
        gate: float = 0.75,
        merge: bool = False,
    ) -> None:
        if int(steps) < 1:
            raise ParameterValidationError(
                f"EuclidSeq steps must be >= 1, got {steps!r}"
            )
        if int(pulses) < 1 or int(pulses) > int(steps):
            raise ParameterValidationError(
                f"EuclidSeq pulses must be in 1..{steps}, got {pulses!r}"
            )
        self.steps: int = int(steps)
        self.pulses: int = int(pulses)
        self.rotation: int = int(rotation)
        self.step_beats: float = max(0.03125, float(step_beats))
        self.bars: float = max(0.25, float(bars))
        self.beats_per_bar: float = max(1.0, float(beats_per_bar))
        self.pitches: tuple[int, ...] = tuple(_clamp_pitch(p) for p in pitches) or (60,)
        self.velocity: int = _clamp_velocity(velocity)
        self.gate: float = float(np.clip(gate, 0.05, 1.0))
        self.merge: bool = bool(merge)

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        mask = _bjorklund_pattern(self.pulses, self.steps, self.rotation)
        total_beats = self.bars * self.beats_per_bar
        generated: list[NoteEvent] = []
        idx = 0
        hit_idx = 0
        t = 0.0
        while t < total_beats - 1e-6:
            if mask[idx % len(mask)]:
                p = self.pitches[hit_idx % len(self.pitches)]
                dur = min(self.step_beats * self.gate, total_beats - t)
                if dur > 1e-4:
                    generated.append(
                        NoteEvent(
                            pitch=p,
                            start_beat=t,
                            duration_beats=dur,
                            velocity=self.velocity,
                        )
                    )
                hit_idx += 1
            idx += 1
            t = idx * self.step_beats
        if self.merge:
            return _sanitize_notes([n.model_copy(deep=True) for n in notes] + generated)
        return _sanitize_notes(generated)

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


def euclid_seq(
    notes: Sequence[NoteEvent],
    *,
    steps: int = 16,
    pulses: int = 5,
    rotation: int = 0,
    step_beats: float = 0.25,
    bars: float = 1.0,
    beats_per_bar: float = 4.0,
    pitches: Sequence[int] = (60,),
    velocity: int = 100,
    gate: float = 0.75,
    merge: bool = False,
) -> list[NoteEvent]:
    return EuclidSeq(
        steps=steps,
        pulses=pulses,
        rotation=rotation,
        step_beats=step_beats,
        bars=bars,
        beats_per_bar=beats_per_bar,
        pitches=pitches,
        velocity=velocity,
        gate=gate,
        merge=merge,
    ).process_notes(notes)


class StepSeq:
    """Programmable melodic/rhythmic step sequencer MIDI stage with swing."""

    def __init__(
        self,
        *,
        pitches: Sequence[int | None] = (60, None, 63, 67, None, 65, 63, 60),
        velocities: Sequence[int] | None = None,
        step_beats: float = 0.25,
        bars: float = 1.0,
        beats_per_bar: float = 4.0,
        gate: float = 0.8,
        swing: float = 0.0,
        merge: bool = False,
    ) -> None:
        if not pitches:
            raise ParameterValidationError(
                "StepSeq pitches sequence must be non-empty."
            )
        self.pitches: tuple[int | None, ...] = tuple(
            None if p is None else _clamp_pitch(p) for p in pitches
        )
        self.velocities: tuple[int, ...] | None = (
            tuple(_clamp_velocity(v) for v in velocities)
            if velocities is not None and len(velocities) > 0
            else None
        )
        self.step_beats: float = max(0.03125, float(step_beats))
        self.bars: float = max(0.25, float(bars))
        self.beats_per_bar: float = max(1.0, float(beats_per_bar))
        self.gate: float = float(np.clip(gate, 0.05, 1.0))
        self.swing: float = float(np.clip(swing, 0.0, 0.5))
        self.merge: bool = bool(merge)

    def process_notes(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        total_beats = self.bars * self.beats_per_bar
        generated: list[NoteEvent] = []
        n_steps = len(self.pitches)
        idx = 0
        t = 0.0
        while t < total_beats - 1e-6:
            p = self.pitches[idx % n_steps]
            if p is not None:
                swing_off = (self.step_beats * self.swing) if (idx % 2 == 1) else 0.0
                start = t + swing_off
                dur = min(self.step_beats * self.gate, total_beats - start)
                vel = (
                    self.velocities[idx % len(self.velocities)]
                    if self.velocities is not None
                    else 100
                )
                if dur > 1e-4:
                    generated.append(
                        NoteEvent(
                            pitch=p,
                            start_beat=start,
                            duration_beats=dur,
                            velocity=vel,
                        )
                    )
            idx += 1
            t = idx * self.step_beats
        if self.merge:
            return _sanitize_notes([n.model_copy(deep=True) for n in notes] + generated)
        return _sanitize_notes(generated)

    def __call__(self, notes: Sequence[NoteEvent]) -> list[NoteEvent]:
        return self.process_notes(notes)


def step_seq(
    notes: Sequence[NoteEvent],
    *,
    pitches: Sequence[int | None] = (60, None, 63, 67, None, 65, 63, 60),
    velocities: Sequence[int] | None = None,
    step_beats: float = 0.25,
    bars: float = 1.0,
    beats_per_bar: float = 4.0,
    gate: float = 0.8,
    swing: float = 0.0,
    merge: bool = False,
) -> list[NoteEvent]:
    return StepSeq(
        pitches=pitches,
        velocities=velocities,
        step_beats=step_beats,
        bars=bars,
        beats_per_bar=beats_per_bar,
        gate=gate,
        swing=swing,
        merge=merge,
    ).process_notes(notes)
