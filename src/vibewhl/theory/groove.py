"""Groove, humanization, strumming, arpeggiation, and phrase dynamics."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vibewhl.theory._errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.theory.events import NoteEvent
from vibewhl.theory.meter import MeterMap


@dataclass(frozen=True)
class GrooveTemplate:
    """Rhythmic feel defining swing, microtiming feel, metric accents, and optional step tables."""

    name: str
    swing_16th: float = 0.0  # 0.0 = straight, 0.15 = light swing, 0.33 = triplet swing
    swing_8th: float = 0.0
    timing_jitter_beats: float = 0.008
    velocity_jitter: int = 5
    downbeat_accent: float = 1.08
    backbeat_accent: float = 1.04
    offbeat_soften: float = 0.86
    grid_beats: float = 0.25
    steps_per_cycle: int = 16
    timing_offsets_beats: tuple[float, ...] | None = None
    velocity_scales: tuple[float, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this groove template to a JSON-safe dictionary."""
        return {
            "name": str(self.name),
            "swing_16th": float(self.swing_16th),
            "swing_8th": float(self.swing_8th),
            "timing_jitter_beats": float(self.timing_jitter_beats),
            "velocity_jitter": int(self.velocity_jitter),
            "downbeat_accent": float(self.downbeat_accent),
            "backbeat_accent": float(self.backbeat_accent),
            "offbeat_soften": float(self.offbeat_soften),
            "grid_beats": float(self.grid_beats),
            "steps_per_cycle": int(self.steps_per_cycle),
            "timing_offsets_beats": (
                [float(v) for v in self.timing_offsets_beats]
                if self.timing_offsets_beats is not None
                else None
            ),
            "velocity_scales": (
                [float(v) for v in self.velocity_scales]
                if self.velocity_scales is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GrooveTemplate:
        """Reconstruct a :class:`GrooveTemplate` from a serialized dictionary."""
        if not isinstance(data, Mapping):
            raise TypeValidationError(
                f"GrooveTemplate.from_dict expected a mapping, got {type(data).__name__}.",
                expected_type="Mapping",
                actual_type=type(data).__name__,
            )
        if "name" not in data:
            raise ParameterValidationError(
                "GrooveTemplate dictionary is missing required key 'name'.",
                parameter="name",
            )
        raw_name = data["name"]
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ParameterValidationError(
                f"GrooveTemplate 'name' must be a non-empty string, got {raw_name!r}.",
                parameter="name",
                value=raw_name,
            )

        def _as_float(key: str, default: float) -> float:
            val = data.get(key, default)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeValidationError(
                    f"GrooveTemplate '{key}' must be a finite number, got {type(val).__name__}.",
                    expected_type="float",
                    actual_type=type(val).__name__,
                )
            fval = float(val)
            if not np.isfinite(fval):
                raise ParameterValidationError(
                    f"GrooveTemplate '{key}' must be finite, got {val!r}.",
                    parameter=key,
                    value=val,
                )
            return fval

        def _as_int(key: str, default: int) -> int:
            val = data.get(key, default)
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeValidationError(
                    f"GrooveTemplate '{key}' must be an int, got {type(val).__name__}.",
                    expected_type="int",
                    actual_type=type(val).__name__,
                )
            return int(val)

        def _as_float_tuple(key: str) -> tuple[float, ...] | None:
            raw = data.get(key)
            if raw is None:
                return None
            if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
                raise TypeValidationError(
                    f"GrooveTemplate '{key}' must be a sequence of numbers or None, "
                    f"got {type(raw).__name__}.",
                    expected_type="Sequence[float] | None",
                    actual_type=type(raw).__name__,
                )
            out_vals: list[float] = []
            for idx, item in enumerate(raw):
                if isinstance(item, bool) or not isinstance(item, (int, float)):
                    raise TypeValidationError(
                        f"GrooveTemplate '{key}[{idx}]' must be a finite number, "
                        f"got {type(item).__name__}.",
                        expected_type="float",
                        actual_type=type(item).__name__,
                    )
                fitem = float(item)
                if not np.isfinite(fitem):
                    raise ParameterValidationError(
                        f"GrooveTemplate '{key}[{idx}]' must be finite, got {item!r}.",
                        parameter=f"{key}[{idx}]",
                        value=item,
                    )
                out_vals.append(fitem)
            return tuple(out_vals)

        grid_beats = _as_float("grid_beats", 0.25)
        if grid_beats <= 0.0:
            raise ParameterValidationError(
                f"GrooveTemplate 'grid_beats' must be > 0, got {grid_beats}.",
                parameter="grid_beats",
                value=grid_beats,
            )
        steps_per_cycle = _as_int("steps_per_cycle", 16)
        if steps_per_cycle < 1:
            raise ParameterValidationError(
                f"GrooveTemplate 'steps_per_cycle' must be >= 1, got {steps_per_cycle}.",
                parameter="steps_per_cycle",
                value=steps_per_cycle,
            )
        return cls(
            name=raw_name,
            swing_16th=_as_float("swing_16th", 0.0),
            swing_8th=_as_float("swing_8th", 0.0),
            timing_jitter_beats=_as_float("timing_jitter_beats", 0.008),
            velocity_jitter=_as_int("velocity_jitter", 5),
            downbeat_accent=_as_float("downbeat_accent", 1.08),
            backbeat_accent=_as_float("backbeat_accent", 1.04),
            offbeat_soften=_as_float("offbeat_soften", 0.86),
            grid_beats=grid_beats,
            steps_per_cycle=steps_per_cycle,
            timing_offsets_beats=_as_float_tuple("timing_offsets_beats"),
            velocity_scales=_as_float_tuple("velocity_scales"),
        )

    def to_json(self, *, compact: bool = False) -> str:
        """Serialize this groove template to a JSON string."""
        if compact:
            return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)


GROOVE_PRESETS: dict[str, GrooveTemplate] = {
    "tight_studio": GrooveTemplate(
        name="tight_studio",
        swing_16th=0.0,
        timing_jitter_beats=0.005,
        velocity_jitter=4,
        downbeat_accent=1.08,
        backbeat_accent=1.05,
        offbeat_soften=0.88,
    ),
    "cinematic_rubato": GrooveTemplate(
        name="cinematic_rubato",
        swing_16th=0.0,
        timing_jitter_beats=0.014,
        velocity_jitter=7,
        downbeat_accent=1.12,
        backbeat_accent=0.96,
        offbeat_soften=0.82,
    ),
    "mpc_swing": GrooveTemplate(
        name="mpc_swing",
        swing_16th=0.14,
        timing_jitter_beats=0.009,
        velocity_jitter=6,
        downbeat_accent=1.10,
        backbeat_accent=1.08,
        offbeat_soften=0.80,
    ),
    "jazz_swing": GrooveTemplate(
        name="jazz_swing",
        swing_8th=0.28,
        timing_jitter_beats=0.012,
        velocity_jitter=8,
        downbeat_accent=1.04,
        backbeat_accent=1.10,
        offbeat_soften=0.84,
    ),
    "jcore_quantized": GrooveTemplate(
        name="jcore_quantized",
        swing_16th=0.0,
        swing_8th=0.0,
        timing_jitter_beats=0.001,
        velocity_jitter=2,
        downbeat_accent=1.12,
        backbeat_accent=1.08,
        offbeat_soften=0.94,
    ),
    "shibuya_bounce": GrooveTemplate(
        name="shibuya_bounce",
        swing_16th=0.10,
        timing_jitter_beats=0.006,
        velocity_jitter=5,
        downbeat_accent=1.09,
        backbeat_accent=1.06,
        offbeat_soften=0.84,
    ),
    "eurobeat_drive": GrooveTemplate(
        name="eurobeat_drive",
        swing_16th=0.0,
        timing_jitter_beats=0.002,
        velocity_jitter=3,
        downbeat_accent=1.08,
        backbeat_accent=1.10,
        offbeat_soften=0.96,
    ),
    "reggae_onedrop": GrooveTemplate(
        name="reggae_onedrop",
        swing_8th=0.14,
        timing_jitter_beats=0.011,
        velocity_jitter=6,
        downbeat_accent=0.88,
        backbeat_accent=1.14,
        offbeat_soften=0.92,
    ),
    "bossa_nova": GrooveTemplate(
        name="bossa_nova",
        swing_16th=0.05,
        timing_jitter_beats=0.007,
        velocity_jitter=5,
        downbeat_accent=1.08,
        backbeat_accent=1.02,
        offbeat_soften=0.86,
    ),
    "afro_12_8": GrooveTemplate(
        name="afro_12_8",
        swing_8th=0.12,
        timing_jitter_beats=0.009,
        velocity_jitter=6,
        downbeat_accent=1.12,
        backbeat_accent=1.06,
        offbeat_soften=0.84,
    ),
    "balkan_aksak": GrooveTemplate(
        name="balkan_aksak",
        swing_16th=0.0,
        timing_jitter_beats=0.006,
        velocity_jitter=5,
        downbeat_accent=1.14,
        backbeat_accent=1.06,
        offbeat_soften=0.84,
    ),
}


def apply_groove(
    notes: Sequence[NoteEvent],
    groove: str | GrooveTemplate = "tight_studio",
    *,
    beats_per_bar: int = 4,
    meter_map: MeterMap | None = None,
    quantize: float = 0.0,
    quantize_grid_beats: float = 0.25,
    timing_amount: float = 1.0,
    random_amount: float = 1.0,
    velocity_amount: float = 1.0,
    global_amount: float = 1.0,
    seed: int = 42,
) -> list[NoteEvent]:
    """Apply deterministic swing, pre-quantization, microtiming, and metric accenting to `notes`.

    Supports Groove Pool controls (``quantize``, ``timing_amount``, ``random_amount``,
    ``velocity_amount``, and ``global_amount`` in ``0.0..1.3``) while preserving exact
    default behavior when omitted.
    """
    if isinstance(groove, str):
        if groove not in GROOVE_PRESETS:
            raise LookupValidationError(
                f"Unknown groove preset {groove!r}. Available: {sorted(GROOVE_PRESETS)}"
            )
        tpl = GROOVE_PRESETS[groove]
    elif isinstance(groove, GrooveTemplate):
        tpl = groove
    else:
        raise TypeValidationError(
            f"apply_groove expected a preset name (str) or GrooveTemplate, "
            f"got {type(groove).__name__}.",
            expected_type="str | GrooveTemplate",
            actual_type=type(groove).__name__,
        )
    if beats_per_bar <= 0:
        raise ParameterValidationError(
            f"beats_per_bar must be > 0, got {beats_per_bar}",
            parameter="beats_per_bar",
            value=beats_per_bar,
        )
    if quantize_grid_beats <= 0.0:
        raise ParameterValidationError(
            f"quantize_grid_beats must be > 0, got {quantize_grid_beats}",
            parameter="quantize_grid_beats",
            value=quantize_grid_beats,
        )
    rng = np.random.default_rng(seed)
    q_amt = float(np.clip(quantize, 0.0, 1.0))
    g_amt = float(np.clip(global_amount, 0.0, 1.3))
    t_scale = max(0.0, float(timing_amount)) * g_amt
    r_scale = max(0.0, float(random_amount)) * g_amt
    v_scale = max(0.0, float(velocity_amount)) * g_amt
    out: list[NoteEvent] = []

    for n in notes:
        b = float(n.start_beat)
        if q_amt > 0.0 and quantize_grid_beats > 0.0:
            snapped = round(b / quantize_grid_beats) * quantize_grid_beats
            b = b + (snapped - b) * q_amt

        bar_pos = b % float(beats_per_bar)

        # Swing delay or explicit per-step timing table
        step_grid = max(1e-4, float(tpl.grid_beats))
        step_cycle = max(1, int(tpl.steps_per_cycle))
        step_idx = round(b / step_grid) % step_cycle

        if tpl.timing_offsets_beats is not None and len(tpl.timing_offsets_beats) > 0:
            swing_shift = float(
                tpl.timing_offsets_beats[step_idx % len(tpl.timing_offsets_beats)]
            )
        else:
            swing_ref = (
                meter_map.beats_to_bar_beat(b)[1] if meter_map is not None else b
            )
            swing_shift = 0.0
            if tpl.swing_8th > 0.0:
                frac_8 = (swing_ref * 2.0) % 2.0
                if abs(frac_8 - 1.0) < 0.15:
                    swing_shift += 0.5 * tpl.swing_8th
            if tpl.swing_16th > 0.0:
                frac_16 = (swing_ref * 4.0) % 2.0
                if abs(frac_16 - 1.0) < 0.15:
                    swing_shift += 0.25 * tpl.swing_16th

        jitter = (
            float(rng.uniform(-tpl.timing_jitter_beats, tpl.timing_jitter_beats))
            * r_scale
        )
        new_start = max(0.0, b + swing_shift * t_scale + jitter)

        # Metric accenting or explicit per-step velocity table
        if tpl.velocity_scales is not None and len(tpl.velocity_scales) > 0:
            raw_accent = float(tpl.velocity_scales[step_idx % len(tpl.velocity_scales)])
        else:
            raw_accent = 1.0
            if meter_map is not None:
                level = meter_map.accent_level_at_beat(b)
                if level == "downbeat":
                    raw_accent = tpl.downbeat_accent
                elif level == "group_accent":
                    raw_accent = tpl.backbeat_accent
                elif level == "beat":
                    raw_accent = 1.0
                else:
                    raw_accent = tpl.offbeat_soften
            else:
                if abs(bar_pos - 0.0) < 0.08:
                    raw_accent = tpl.downbeat_accent
                elif beats_per_bar >= 4 and (
                    abs(bar_pos - 1.0) < 0.08 or abs(bar_pos - 3.0) < 0.08
                ):
                    raw_accent = tpl.backbeat_accent
                elif (
                    abs((b * 2.0) - round(b * 2.0)) > 0.08
                    or abs(bar_pos - round(bar_pos)) > 0.08
                ):
                    raw_accent = tpl.offbeat_soften

        accent = 1.0 + (raw_accent - 1.0) * v_scale
        vel_jitter_bound = round(tpl.velocity_jitter * r_scale)
        dv = (
            int(rng.integers(-vel_jitter_bound, vel_jitter_bound + 1))
            if vel_jitter_bound > 0
            else 0
        )
        new_vel = int(np.clip(round(n.velocity * accent) + dv, 1, 127))

        out.append(
            n.model_copy(
                deep=True, update={"start_beat": new_start, "velocity": new_vel}
            )
        )
    return out


def extract_groove(
    notes: Sequence[NoteEvent],
    *,
    name: str = "extracted",
    grid_beats: float = 0.25,
    beats_per_bar: int = 4,
) -> GrooveTemplate:
    """Extract a reusable ``GrooveTemplate`` (swing, jitter, and metric accents) from a note sequence."""
    if grid_beats <= 0.0:
        raise ValueError(f"grid_beats must be > 0, got {grid_beats}")
    if beats_per_bar <= 0:
        raise ValueError(f"beats_per_bar must be > 0, got {beats_per_bar}")
    steps_per_cycle = max(1, round(float(beats_per_bar) / float(grid_beats)))
    if not notes:
        return GrooveTemplate(
            name=name,
            timing_jitter_beats=0.0,
            velocity_jitter=0,
            grid_beats=float(grid_beats),
            steps_per_cycle=steps_per_cycle,
            timing_offsets_beats=tuple(0.0 for _ in range(steps_per_cycle)),
            velocity_scales=tuple(1.0 for _ in range(steps_per_cycle)),
        )

    step_offsets: list[list[float]] = [[] for _ in range(steps_per_cycle)]
    step_vels: list[list[float]] = [[] for _ in range(steps_per_cycle)]
    off8_delays: list[float] = []
    off16_delays: list[float] = []
    residuals: list[float] = []
    downbeat_vels: list[float] = []
    backbeat_vels: list[float] = []
    offbeat_vels: list[float] = []
    all_vels = [float(n.velocity) for n in notes]
    mean_vel = float(np.mean(all_vels)) if all_vels else 100.0
    mean_vel = max(1.0, mean_vel)

    for n in notes:
        b = float(n.start_beat)
        nearest_grid = round(b / grid_beats) * grid_beats
        delta = b - nearest_grid
        grid_idx = round(b / grid_beats)
        step_slot = grid_idx % steps_per_cycle
        step_offsets[step_slot].append(
            float(np.clip(delta, -0.5 * grid_beats, 0.5 * grid_beats))
        )
        step_vels[step_slot].append(float(n.velocity))

        # Detect 8th-note offbeats (odd multiples of 0.5) and 16th-note offbeats (odd multiples of 0.25)
        if abs(grid_beats - 0.25) < 1e-6:
            if grid_idx % 2 == 1:
                off16_delays.append(delta)
            elif grid_idx % 4 == 2:
                off8_delays.append(delta)
            else:
                residuals.append(abs(delta))
        elif abs(grid_beats - 0.5) < 1e-6:
            if grid_idx % 2 == 1:
                off8_delays.append(delta)
            else:
                residuals.append(abs(delta))
        else:
            residuals.append(abs(delta))

        bar_pos = nearest_grid % float(beats_per_bar)
        if abs(bar_pos) < 0.08:
            downbeat_vels.append(float(n.velocity))
        elif beats_per_bar >= 4 and (
            abs(bar_pos - 1.0) < 0.08 or abs(bar_pos - 3.0) < 0.08
        ):
            backbeat_vels.append(float(n.velocity))
        elif abs(bar_pos - round(bar_pos)) > 0.08:
            offbeat_vels.append(float(n.velocity))

    swing_8th = (
        float(np.clip(np.median(off8_delays) / 0.5, 0.0, 0.45)) if off8_delays else 0.0
    )
    swing_16th = (
        float(np.clip(np.median(off16_delays) / 0.25, 0.0, 0.45))
        if off16_delays
        else 0.0
    )
    timing_jitter = float(np.clip(np.std(residuals) if residuals else 0.0, 0.0, 0.05))
    vel_jitter = (
        int(np.clip(round(float(np.std(all_vels)) * 0.25), 0, 16))
        if len(all_vels) > 1
        else 0
    )

    downbeat_acc = (
        float(np.clip(np.mean(downbeat_vels) / mean_vel, 0.7, 1.3))
        if downbeat_vels
        else 1.0
    )
    backbeat_acc = (
        float(np.clip(np.mean(backbeat_vels) / mean_vel, 0.7, 1.3))
        if backbeat_vels
        else 1.0
    )
    offbeat_soft = (
        float(np.clip(np.mean(offbeat_vels) / mean_vel, 0.5, 1.15))
        if offbeat_vels
        else 0.92
    )

    timing_table = tuple(
        round(float(np.median(vals)), 5) if vals else 0.0 for vals in step_offsets
    )
    velocity_table = tuple(
        round(float(np.clip(np.mean(vals) / mean_vel, 0.4, 1.5)), 4) if vals else 1.0
        for vals in step_vels
    )

    return GrooveTemplate(
        name=name,
        swing_16th=round(swing_16th, 4),
        swing_8th=round(swing_8th, 4),
        timing_jitter_beats=round(timing_jitter, 5),
        velocity_jitter=vel_jitter,
        downbeat_accent=round(downbeat_acc, 4),
        backbeat_accent=round(backbeat_acc, 4),
        offbeat_soften=round(offbeat_soft, 4),
        grid_beats=float(grid_beats),
        steps_per_cycle=steps_per_cycle,
        timing_offsets_beats=timing_table,
        velocity_scales=velocity_table,
    )


def strum_chord(
    pitches: Sequence[int],
    start_beat: float,
    duration_beats: float,
    *,
    velocity: int = 96,
    spread_beats: float = 0.06,
    direction: str = "down",
    channel: int = 0,
) -> list[NoteEvent]:
    """Turn a chord voicing into a realistic guitar/harp/piano strum with staggered onsets."""
    ordered = sorted(pitches) if direction == "down" else sorted(pitches, reverse=True)
    n = len(ordered)
    if n == 0:
        return []
    step = spread_beats / max(1, n - 1) if n > 1 else 0.0
    events: list[NoteEvent] = []
    for i, pitch in enumerate(ordered):
        dt = i * step
        # Slight natural roll-off across strings
        vel = int(np.clip(velocity - i * 2, 1, 127))
        dur = max(0.05, duration_beats - dt)
        events.append(
            NoteEvent(
                pitch=int(pitch),
                start_beat=start_beat + dt,
                duration_beats=dur,
                velocity=vel,
                channel=channel,
            )
        )
    return events


def arpeggiate(
    pitches: Sequence[int],
    start_beat: float,
    total_beats: float,
    *,
    step_beats: float = 0.25,
    pattern: str = "up",
    velocity: int = 92,
    gate: float = 0.85,
    channel: int = 0,
) -> list[NoteEvent]:
    """Generate a musical arpeggio over `pitches` across `total_beats`."""
    ordered = sorted(pitches)
    if not ordered or total_beats <= 0 or step_beats <= 0:
        return []
    if pattern == "down":
        seq = list(reversed(ordered))
    elif pattern == "updown" and len(ordered) > 2:
        seq = ordered + list(reversed(ordered[1:-1]))
    elif pattern == "broken" and len(ordered) >= 3:
        seq = [ordered[0], ordered[2], ordered[1], ordered[-1]]
    else:
        seq = ordered

    notes: list[NoteEvent] = []
    n_steps = round(total_beats / step_beats)
    for i in range(n_steps):
        t = start_beat + i * step_beats
        if t >= start_beat + total_beats - 1e-6:
            break
        p = seq[i % len(seq)]
        # Subtle pulse accent on down-steps
        vel = int(np.clip(velocity + (6 if i % len(seq) == 0 else -4), 1, 127))
        notes.append(
            NoteEvent(
                pitch=int(p),
                start_beat=t,
                duration_beats=max(0.04, step_beats * gate),
                velocity=vel,
                channel=channel,
            )
        )
    return notes


def shape_dynamics(
    notes: Sequence[NoteEvent],
    *,
    start_beat: float,
    end_beat: float,
    start_scale: float = 0.7,
    end_scale: float = 1.15,
) -> list[NoteEvent]:
    """Apply a smooth crescendo/decrescendo velocity hairpin across `[start_beat, end_beat]`."""
    span = max(1e-6, end_beat - start_beat)
    out: list[NoteEvent] = []
    for n in notes:
        if start_beat <= n.start_beat <= end_beat:
            t = (n.start_beat - start_beat) / span
            scale = start_scale + t * (end_scale - start_scale)
            vel = int(np.clip(round(n.velocity * scale), 1, 127))
        else:
            vel = n.velocity
        out.append(n.model_copy(deep=True, update={"velocity": vel}))
    return out


def octave_bass(
    bass_midi: int,
    start_beat: float,
    duration_beats: float,
    *,
    step_beats: float = 0.5,
    velocity: int = 104,
    gate: float = 0.78,
    channel: int = 0,
) -> list[NoteEvent]:
    """Generate Eurobeat / J-Core / Anisong alternating root-octave bass notes."""
    if duration_beats <= 0 or step_beats <= 0:
        return []
    notes: list[NoteEvent] = []
    n_steps = round(duration_beats / step_beats)
    for i in range(n_steps):
        t = start_beat + i * step_beats
        if t >= start_beat + duration_beats - 1e-6:
            break
        is_off = (i % 2) == 1
        pitch = int(np.clip(bass_midi + (12 if is_off else 0), 0, 127))
        vel = int(np.clip(velocity - (6 if is_off else 0), 1, 127))
        notes.append(
            NoteEvent(
                pitch=pitch,
                start_beat=t,
                duration_beats=max(0.04, step_beats * gate),
                velocity=vel,
                channel=channel,
            )
        )
    return notes


def anime_piano_comp(
    voicing: Sequence[int],
    start_beat: float,
    duration_beats: float,
    *,
    pattern: str = "syncopated",
    velocity: int = 94,
    channel: int = 0,
) -> list[NoteEvent]:
    """Generate J-Pop / anime piano comping rhythms over `voicing`.

    Patterns:
    - `'syncopated'`: classic J-Pop `1 — 2& — 4` rhythm (1.5 + 1.5 + 1.0 beats per 4/4 bar).
    - `'driving_8ths'`: energetic rock/idol 8th-note pulse with beat accents.
    - `'ballad_arp'`: broken chord flow across 8th notes.
    """
    ordered = sorted(int(p) for p in voicing)
    if not ordered or duration_beats <= 0:
        return []
    pat = pattern.strip().lower()
    if pat == "ballad_arp":
        return arpeggiate(
            ordered,
            start_beat=start_beat,
            total_beats=duration_beats,
            step_beats=0.5,
            pattern="updown",
            velocity=velocity,
            gate=0.92,
            channel=channel,
        )

    events: list[NoteEvent] = []
    if pat == "driving_8ths":
        step = 0.5
        n_steps = round(duration_beats / step)
        for i in range(n_steps):
            t = start_beat + i * step
            if t >= start_beat + duration_beats - 1e-6:
                break
            vel = int(
                np.clip(
                    velocity + (6 if i % 4 == 0 else (-4 if i % 2 == 1 else 0)), 1, 127
                )
            )
            for p in ordered:
                events.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=t,
                        duration_beats=step * 0.85,
                        velocity=vel,
                        channel=channel,
                    )
                )
        return events

    # Default: 'syncopated' (1, 2&, 4 per 4-beat bar -> offsets 0.0, 1.5, 3.0)
    bar_offsets = ((0.0, 1.4, 1.05), (1.5, 1.4, 0.96), (3.0, 0.92, 0.92))
    cursor = 0.0
    while cursor < duration_beats - 1e-6:
        for off, dur, vel_scale in bar_offsets:
            t_rel = cursor + off
            if t_rel >= duration_beats - 1e-6:
                break
            clipped_dur = min(dur, duration_beats - t_rel)
            vel = int(np.clip(round(velocity * vel_scale), 1, 127))
            for p in ordered:
                events.append(
                    NoteEvent(
                        pitch=p,
                        start_beat=start_beat + t_rel,
                        duration_beats=max(0.05, clipped_dur),
                        velocity=vel,
                        channel=channel,
                    )
                )
        cursor += 4.0
    return events


def jrock_strum_16th(
    pitches: Sequence[int],
    start_beat: float,
    duration_beats: float,
    *,
    velocity: int = 96,
    channel: int = 0,
) -> list[NoteEvent]:
    """Generate a syncopated 16th-note J-Rock / Vocaloid rhythm guitar/synth strum pattern."""
    ordered = sorted(int(p) for p in pitches)
    if not ordered or duration_beats <= 0:
        return []
    # 16th-note slots in one 4/4 bar: (slot_idx, direction, gate_slots, vel_scale)
    hits = (
        (0, "down", 2.5, 1.08),
        (3, "up", 1.5, 0.90),
        (5, "up", 1.0, 0.86),
        (6, "down", 1.8, 1.00),
        (8, "down", 1.8, 1.04),
        (10, "up", 1.5, 0.92),
        (12, "down", 1.0, 1.00),
        (13, "up", 1.5, 0.88),
        (15, "up", 0.9, 0.94),
    )
    events: list[NoteEvent] = []
    bar_start = 0.0
    while bar_start < duration_beats - 1e-6:
        for slot, direction, gate_slots, vscale in hits:
            t_rel = bar_start + slot * 0.25
            if t_rel >= duration_beats - 1e-6:
                break
            dur = min(gate_slots * 0.25, duration_beats - t_rel)
            vel = int(np.clip(round(velocity * vscale), 1, 127))
            events.extend(
                strum_chord(
                    ordered,
                    start_beat=start_beat + t_rel,
                    duration_beats=max(0.05, dur),
                    velocity=vel,
                    spread_beats=0.025,
                    direction=direction,
                    channel=channel,
                )
            )
        bar_start += 4.0
    return events


@dataclass(frozen=True)
class RhythmPattern:
    """Immutable world rhythm cycle defined by beat offsets, velocity scales, and labels."""

    name: str
    cycle_beats: float
    hits: tuple[tuple[float, float, str], ...]

    def __post_init__(self) -> None:
        if self.cycle_beats <= 0:
            raise ValueError(f"cycle_beats must be positive, got {self.cycle_beats}")
        for offset, vel_scale, label in self.hits:
            if not (0.0 <= offset < self.cycle_beats):
                raise ValueError(
                    f"Hit offset {offset} out of range [0, {self.cycle_beats}) "
                    f"for pattern {self.name!r} ({label!r})"
                )
            if vel_scale < 0.0:
                raise ValueError(
                    f"Hit velocity_scale must be non-negative, got {vel_scale} "
                    f"for pattern {self.name!r} ({label!r})"
                )


_WEST_AFRICAN_BELL_12_8 = RhythmPattern(
    name="west_african_bell_12_8",
    cycle_beats=6.0,
    hits=(
        (0.0, 1.0, "bell"),
        (1.0, 0.85, "bell"),
        (2.0, 0.9, "bell"),
        (2.5, 0.8, "bell"),
        (3.5, 0.9, "bell"),
        (4.5, 0.85, "bell"),
        (5.5, 0.8, "bell"),
    ),
)

RHYTHM_PATTERNS: dict[str, RhythmPattern] = {
    # Afro-Cuban / Brazilian
    "son_clave_3_2": RhythmPattern(
        name="son_clave_3_2",
        cycle_beats=8.0,
        hits=(
            (0.0, 1.0, "clave"),
            (1.5, 0.85, "clave"),
            (3.0, 0.9, "clave"),
            (5.0, 0.85, "clave"),
            (6.0, 0.95, "clave"),
        ),
    ),
    "son_clave_2_3": RhythmPattern(
        name="son_clave_2_3",
        cycle_beats=8.0,
        hits=(
            (1.0, 0.85, "clave"),
            (2.0, 0.95, "clave"),
            (4.0, 1.0, "clave"),
            (5.5, 0.85, "clave"),
            (7.0, 0.9, "clave"),
        ),
    ),
    "rumba_clave_3_2": RhythmPattern(
        name="rumba_clave_3_2",
        cycle_beats=8.0,
        hits=(
            (0.0, 1.0, "clave"),
            (1.5, 0.85, "clave"),
            (3.5, 0.9, "clave"),
            (5.0, 0.85, "clave"),
            (6.0, 0.95, "clave"),
        ),
    ),
    "rumba_clave_2_3": RhythmPattern(
        name="rumba_clave_2_3",
        cycle_beats=8.0,
        hits=(
            (1.0, 0.85, "clave"),
            (2.0, 0.95, "clave"),
            (4.0, 1.0, "clave"),
            (5.5, 0.85, "clave"),
            (7.5, 0.9, "clave"),
        ),
    ),
    "bossa_nova": RhythmPattern(
        name="bossa_nova",
        cycle_beats=8.0,
        hits=(
            (0.0, 1.0, "clave"),
            (1.5, 0.85, "clave"),
            (3.0, 0.9, "clave"),
            (5.0, 0.85, "clave"),
            (6.5, 0.9, "clave"),
        ),
    ),
    "tresillo": RhythmPattern(
        name="tresillo",
        cycle_beats=4.0,
        hits=(
            (0.0, 1.0, "clave"),
            (1.5, 0.85, "clave"),
            (3.0, 0.9, "clave"),
        ),
    ),
    # West African 12/8 Bell (7 hits across 12 eighth-note pulses = 6.0 quarter-note beats)
    "west_african_bell_12_8": _WEST_AFRICAN_BELL_12_8,
    "agogo_12_8": _WEST_AFRICAN_BELL_12_8,
    # Indian Talas (1 matra = 1.0 quarter-note beat)
    "tala_teental": RhythmPattern(
        name="tala_teental",
        cycle_beats=16.0,
        hits=(
            (0.0, 1.0, "sam"),
            (4.0, 0.85, "tali"),
            (8.0, 0.55, "khali"),
            (12.0, 0.85, "tali"),
        ),
    ),
    "tala_jhaptal": RhythmPattern(
        name="tala_jhaptal",
        cycle_beats=10.0,
        hits=(
            (0.0, 1.0, "sam"),
            (2.0, 0.85, "tali"),
            (5.0, 0.55, "khali"),
            (7.0, 0.85, "tali"),
        ),
    ),
    "tala_rupak": RhythmPattern(
        name="tala_rupak",
        cycle_beats=7.0,
        hits=(
            (0.0, 0.65, "khali"),
            (3.0, 0.9, "tali"),
            (5.0, 0.85, "tali"),
        ),
    ),
    "tala_adi": RhythmPattern(
        name="tala_adi",
        cycle_beats=8.0,
        hits=(
            (0.0, 1.0, "sam"),
            (4.0, 0.85, "tali"),
            (6.0, 0.85, "tali"),
        ),
    ),
    # Balkan Aksak (1 eighth-note = 0.5 quarter-note beats)
    "aksak_7_8": RhythmPattern(
        name="aksak_7_8",
        cycle_beats=3.5,
        hits=(
            (0.0, 1.0, "accent"),
            (1.0, 0.8, "accent"),
            (2.0, 0.85, "accent"),
        ),
    ),
    "aksak_9_8": RhythmPattern(
        name="aksak_9_8",
        cycle_beats=4.5,
        hits=(
            (0.0, 1.0, "accent"),
            (1.0, 0.8, "accent"),
            (2.0, 0.8, "accent"),
            (3.0, 0.85, "accent"),
        ),
    ),
    "aksak_11_8": RhythmPattern(
        name="aksak_11_8",
        cycle_beats=5.5,
        hits=(
            (0.0, 1.0, "accent"),
            (1.0, 0.8, "accent"),
            (2.0, 0.85, "accent"),
            (3.5, 0.8, "accent"),
            (4.5, 0.8, "accent"),
        ),
    ),
    # Reggae / Dub
    "reggae_onedrop": RhythmPattern(
        name="reggae_onedrop",
        cycle_beats=4.0,
        hits=(
            (0.5, 0.7, "skank"),
            (1.5, 0.7, "skank"),
            (2.0, 1.0, "onedrop"),
            (2.5, 0.7, "skank"),
            (3.5, 0.7, "skank"),
        ),
    ),
}


def _clamp_velocity(value: float) -> int:
    return max(1, min(127, round(value)))


def render_rhythm_pattern(
    pattern: str | RhythmPattern,
    *,
    pitch: int = 36,
    start_beat: float = 0.0,
    cycles: int = 1,
    velocity: int = 100,
    note_duration_beats: float = 0.25,
    channel: int = 9,
    label_pitches: dict[str, int] | None = None,
) -> list[NoteEvent]:
    """Render a named or explicit RhythmPattern into timeline NoteEvents."""
    if isinstance(pattern, str):
        if pattern not in RHYTHM_PATTERNS:
            available = ", ".join(sorted(RHYTHM_PATTERNS))
            raise ValueError(
                f"Unknown rhythm pattern {pattern!r}. Available: {available}"
            )
        pat = RHYTHM_PATTERNS[pattern]
    else:
        pat = pattern

    if cycles < 1:
        raise ValueError(f"cycles must be >= 1, got {cycles}")
    if note_duration_beats <= 0:
        raise ValueError(f"note_duration_beats must be > 0, got {note_duration_beats}")

    events: list[NoteEvent] = []
    for cycle_idx in range(cycles):
        cycle_start = start_beat + cycle_idx * pat.cycle_beats
        for offset, vel_scale, label in pat.hits:
            hit_pitch = label_pitches.get(label, pitch) if label_pitches else pitch
            events.append(
                NoteEvent(
                    pitch=int(hit_pitch),
                    start_beat=cycle_start + offset,
                    duration_beats=note_duration_beats,
                    velocity=_clamp_velocity(velocity * vel_scale),
                    channel=channel,
                )
            )
    return events


def polyrhythm_events(
    ratio: tuple[int, int],
    *,
    start_beat: float = 0.0,
    span_beats: float = 4.0,
    cycles: int = 1,
    pitches: tuple[int, int] = (60, 67),
    velocity: int = 96,
    channel: int = 0,
) -> list[NoteEvent]:
    """Generate two-voice m:n polyrhythm NoteEvents evenly spaced across span_beats."""
    m, n = ratio
    if m < 1 or n < 1:
        raise ValueError(f"Polyrhythm ratio entries must be >= 1, got {ratio}")
    if span_beats <= 0:
        raise ValueError(f"span_beats must be > 0, got {span_beats}")
    if cycles < 1:
        raise ValueError(f"cycles must be >= 1, got {cycles}")

    clamped_vel = _clamp_velocity(velocity)
    events: list[NoteEvent] = []
    for cycle_idx in range(cycles):
        cycle_start = start_beat + cycle_idx * span_beats
        for count, voice_pitch in ((m, pitches[0]), (n, pitches[1])):
            step = span_beats / count
            dur = min(0.25, step * 0.9)
            for i in range(count):
                events.append(
                    NoteEvent(
                        pitch=int(voice_pitch),
                        start_beat=cycle_start + i * step,
                        duration_beats=dur,
                        velocity=clamped_vel,
                        channel=channel,
                    )
                )
    events.sort(key=lambda ev: (ev.start_beat, ev.pitch))
    return events


def tuplet_events(
    pitches: Sequence[int],
    *,
    start_beat: float = 0.0,
    over_beats: float = 1.0,
    velocity: int = 96,
    gate: float = 0.9,
    channel: int = 0,
) -> list[NoteEvent]:
    """Divide over_beats evenly across len(pitches) notes (triplets, quintuplets, etc.)."""
    if not pitches:
        return []
    if over_beats <= 0:
        raise ValueError(f"over_beats must be > 0, got {over_beats}")
    if not (0.0 < gate <= 1.0):
        raise ValueError(f"gate must be in (0, 1], got {gate}")

    step = over_beats / len(pitches)
    dur = step * gate
    clamped_vel = _clamp_velocity(velocity)
    return [
        NoteEvent(
            pitch=int(p),
            start_beat=start_beat + idx * step,
            duration_beats=dur,
            velocity=clamped_vel,
            channel=channel,
        )
        for idx, p in enumerate(pitches)
    ]


def quantize_notes(
    notes: Sequence[NoteEvent],
    *,
    grid_beats: float = 0.25,
    strength: float = 1.0,
    swing: float = 0.0,
    quantize_end: bool = False,
    sensitivity: float = 1.0,
) -> list[NoteEvent]:
    """Shared rhythmic quantization engine supporting swing, note-end snapping, and sensitivity window.

    ``sensitivity`` in ``(0.0, 1.0]`` restricts quantization to notes within
    ``sensitivity * (grid_beats / 2)`` of a grid line (notes further away are left
    untouched, matching Logic/Cubase/Live Q-range behavior).
    """
    step = float(grid_beats)
    if step <= 0.0:
        from vibewhl.theory._errors import ParameterValidationError

        raise ParameterValidationError(f"grid_beats must be > 0, got {grid_beats}")
    s = float(np.clip(strength, 0.0, 1.0))
    sw = float(np.clip(swing, -1.0, 1.0))
    sens = float(np.clip(sensitivity, 0.0, 1.0))
    max_dist = sens * (step * 0.5)

    def _snap_pos(pos: float) -> float:
        idx = round(pos / step)
        target = float(idx) * step
        if abs(sw) > 1e-9 and (idx % 2 == 1):
            target += sw * (step * 0.5)
        if abs(pos - target) > max_dist + 1e-9:
            return pos
        return max(0.0, pos + (target - pos) * s)

    out: list[NoteEvent] = []
    for n in notes:
        new_start = _snap_pos(float(n.start_beat))
        new_dur = float(n.duration_beats)
        if quantize_end:
            old_end = float(n.start_beat) + new_dur
            snapped_end = _snap_pos(old_end)
            new_dur = max(0.02, snapped_end - new_start)
        out.append(
            n.model_copy(
                deep=True,
                update={
                    "start_beat": float(new_start),
                    "duration_beats": float(new_dur),
                },
            )
        )
    out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
    return out


def humanize_notes_grouped(
    notes: Sequence[NoteEvent],
    *,
    timing_beats: float = 0.015,
    velocity_range: int = 8,
    duration_jitter_beats: float = 0.0,
    preserve_chords: bool = False,
    chord_window_beats: float = 0.02,
    seed: int = 42,
) -> list[NoteEvent]:
    """Shared deterministic humanizer with optional chord-onset preservation."""
    rng = np.random.default_rng(int(seed))
    tb = max(0.0, float(timing_beats))
    vr = max(0, int(velocity_range))
    dj = max(0.0, float(duration_jitter_beats))

    if not preserve_chords:
        out: list[NoteEvent] = []
        for n in notes:
            dt = float(rng.uniform(-tb, tb)) if tb > 0.0 else 0.0
            dv = int(rng.integers(-vr, vr + 1)) if vr > 0 else 0
            dd = float(rng.uniform(-dj, dj)) if dj > 0.0 else 0.0
            out.append(
                n.model_copy(
                    deep=True,
                    update={
                        "start_beat": max(0.0, float(n.start_beat) + dt),
                        "duration_beats": max(0.02, float(n.duration_beats) + dd),
                        "velocity": int(np.clip(int(n.velocity) + dv, 1, 127)),
                    },
                )
            )
        return out

    # Group near-simultaneous notes into chords so they share a common timing offset
    indexed = sorted(enumerate(notes), key=lambda pair: float(pair[1].start_beat))
    results: list[tuple[int, NoteEvent]] = []
    i = 0
    win = max(1e-6, float(chord_window_beats))
    while i < len(indexed):
        base_t = float(indexed[i][1].start_beat)
        j = i + 1
        while j < len(indexed) and float(indexed[j][1].start_beat) - base_t <= win:
            j += 1
        group_dt = float(rng.uniform(-tb, tb)) if tb > 0.0 else 0.0
        for orig_idx, n in indexed[i:j]:
            dv = int(rng.integers(-vr, vr + 1)) if vr > 0 else 0
            dd = float(rng.uniform(-dj, dj)) if dj > 0.0 else 0.0
            results.append(
                (
                    orig_idx,
                    n.model_copy(
                        deep=True,
                        update={
                            "start_beat": max(0.0, float(n.start_beat) + group_dt),
                            "duration_beats": max(0.02, float(n.duration_beats) + dd),
                            "velocity": int(np.clip(int(n.velocity) + dv, 1, 127)),
                        },
                    ),
                )
            )
        i = j
    results.sort(key=lambda pair: pair[0])
    return [ev for _, ev in results]
