"""Shared leaf parameter metadata (`Param`, `ParameterSpec`).

Lives in Layer 1 (`vibewhl.core.params`) with zero internal `vibewhl` imports so
`core`, `fx`, `instruments`, and `assembly` can all reference parameter metadata
without introducing upward imports or circular dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "CANONICAL_PARAM_SCALES",
    "Param",
    "ParameterSpec",
    "infer_param_metadata",
]

CANONICAL_PARAM_SCALES: frozenset[str] = frozenset(
    {
        "normalized_0_1",
        "bipolar_ratio",
        "linear",
        "log_hz",
        "db",
        "q_factor",
        "ratio",
        "ratio_string",
        "beat_division",
        "time_ms",
        "time_s",
        "midi_note",
        "categorical",
        "boolean",
        "curve",
    }
)


@dataclass(frozen=True)
class Param:
    """Co-located parameter metadata for ``typing.Annotated`` signatures."""

    min: float | None = None
    max: float | None = None
    unit: str | None = None
    description: str | None = None
    choices: tuple[Any, ...] | None = None
    step: float | None = None
    scale: str | None = None
    value_type: str | None = None
    deprecated: bool = False

    @property
    def range(self) -> list[float | None] | None:
        if self.min is None and self.max is None:
            return None
        return [self.min, self.max]


@dataclass(frozen=True)
class ParameterSpec:
    """Metadata for a single automatable instrument parameter.

    ``min_value`` and ``max_value`` are emitted as ``None`` whenever an upstream
    DSP parameter has no physical limit (never invented).
    """

    name: str
    default: float
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None
    unit: str | None = None
    description: str | None = None
    scale: str | None = None
    value_type: str | None = None
    choices: tuple[Any, ...] | None = None

    @property
    def range(self) -> tuple[float | None, float | None] | None:
        """Return ``(min_value, max_value)`` if at least one bound exists, else ``None``."""
        if self.min_value is None and self.max_value is None:
            return None
        return (self.min_value, self.max_value)

    def __getitem__(self, key: str) -> Any:
        if key == "default":
            return self.default
        if key == "min":
            return self.min_value
        if key == "max":
            return self.max_value
        if key == "step":
            return self.step
        if key == "name":
            return self.name
        if key == "unit":
            return self.unit
        if key == "description":
            return self.description
        if key == "scale":
            return self.scale
        if key == "value_type":
            return self.value_type
        if key == "choices":
            return self.choices
        raise KeyError(key)


def _infer_value_type(
    annotation: str | None, default: Any, choices: list[Any] | tuple[Any, ...] | None
) -> str:
    ann = (annotation or "").strip()
    if ann:
        low = ann.lower()
        if low == "bool" or low.startswith("bool |"):
            return "bool"
        if low.startswith(("literal[", "str |")) or low == "str":
            return "str"
        if low == "int" or low.startswith("int |"):
            return "int"
        if low == "float" or low.startswith("float |"):
            return "float"
        if any(tok in low for tok in ("sequence", "list", "tuple", "iterable")):
            return "list"
        if any(tok in low for tok in ("mapping", "dict")):
            return "dict"
    if isinstance(default, bool):
        return "bool"
    if isinstance(default, int):
        return "int"
    if isinstance(default, float):
        return "float"
    if isinstance(default, str):
        return "str"
    if isinstance(default, (list, tuple)):
        return "list"
    if isinstance(default, dict):
        return "dict"
    if choices:
        first = choices[0]
        if isinstance(first, bool):
            return "bool"
        if isinstance(first, int):
            return "int"
        if isinstance(first, float):
            return "float"
        if isinstance(first, str):
            return "str"
    return "object"


def infer_param_metadata(
    name: str,
    *,
    annotation: str | None = None,
    default: Any = None,
    param_range: list[float | None] | tuple[float | None, float | None] | None = None,
    unit: str | None = None,
    scale: str | None = None,
    value_type: str | None = None,
    choices: list[Any] | tuple[Any, ...] | None = None,
    description: str | None = None,
) -> tuple[str, str, str, str]:
    """Deterministically resolve ``(unit, scale, value_type, description)`` for a catalog param.

    Explicitly provided values are preserved; missing fields are inferred from
    canonical naming, type, choice, and range conventions without ever inventing
    numeric bounds (ADR 0008).
    """
    low = name.strip().lower()
    vtype = value_type or _infer_value_type(annotation, default, choices)

    # 1. Resolve unit
    resolved_unit = unit.strip() if isinstance(unit, str) and unit.strip() else None
    is_beat_div_str = isinstance(default, str) and (
        low in ("note", "rate", "slice_note", "step_div", "division", "note_value")
        or any(default.endswith(sfx) for sfx in ("n", "n.", "nt"))
        or (default.startswith("1/") and default[2:].rstrip("dt").isdigit())
    )
    if resolved_unit is None:
        if is_beat_div_str:
            resolved_unit = "beats"
        elif vtype == "bool" or choices or vtype == "str":
            resolved_unit = "none"
        elif low.endswith(("_hz", "_freq", "freq", "frequency", "cutoff", "crossover")):
            resolved_unit = "Hz"
        elif low.endswith("_db") or low in (
            "gain",
            "gain_db",
            "trim",
            "fader",
            "threshold",
            "ceiling",
            "makeup",
            "knee",
            "lufs",
            "target_lufs",
            "boost",
            "cut",
            "attenuation",
        ):
            resolved_unit = "dB"
        elif low.endswith("_ms") or low in (
            "pre_delay",
            "predelay",
            "lookahead",
            "delay",
            "hold",
        ):
            resolved_unit = "ms"
        elif low.endswith(("_s", "_sec", "_seconds")) or low in (
            "attack",
            "decay",
            "release",
            "duration",
            "tail",
            "rt60",
            "reverb_time",
        ):
            resolved_unit = "s"
        elif low.endswith(("_beats", "_beat")) or low in (
            "grid",
            "step_beats",
            "rate_beats",
            "length_beats",
            "duration_beats",
        ):
            resolved_unit = "beats"
        elif "bpm" in low or low == "tempo":
            resolved_unit = "BPM"
        elif "semitone" in low or low in ("transpose", "pitch_shift", "shift"):
            resolved_unit = "semitones"
        elif "cent" in low or "detune" in low:
            resolved_unit = "cents"
        elif low in (
            "pitch",
            "note",
            "midi_note",
            "root_note",
            "root_midi",
            "low_note",
            "high_note",
            "min_note",
            "max_note",
            "velocity",
            "low_vel",
            "high_vel",
            "min_vel",
            "max_vel",
        ):
            resolved_unit = "MIDI"
        elif low.endswith("_samples") or low in ("n_fft", "hop_length", "window_size"):
            resolved_unit = "samples"
        elif low in ("q", "q_factor", "bandwidth"):
            resolved_unit = "Q"
        elif low in (
            "mix",
            "wet",
            "dry",
            "dry_wet",
            "pan",
            "width",
            "depth",
            "amount",
            "feedback",
            "resonance",
            "drive",
            "sustain",
            "morph",
            "ratio",
            "probability",
            "swing",
            "damping",
            "brightness",
            "warmth",
            "saturation",
            "spread",
            "stereo_width",
            "level",
            "volume",
            "balance",
            "bias",
            "skew",
            "tone",
            "color",
            "room_size",
            "size",
            "density",
            "diffusion",
            "modulation",
            "rate",
            "speed",
            "intensity",
            "strength",
            "sensitivity",
            "smooth",
            "smoothing",
            "curve",
            "slope",
            "shape",
        ):
            resolved_unit = "ratio"
        elif low in (
            "seed",
            "voices",
            "num_voices",
            "stages",
            "bands",
            "octaves",
            "octave",
            "channel",
            "oversample",
            "order",
            "steps",
            "bars",
            "count",
            "taps",
            "poles",
        ):
            resolved_unit = "count"
        else:
            resolved_unit = "none"

    # 2. Resolve canonical scale
    resolved_scale = (
        scale if isinstance(scale, str) and scale in CANONICAL_PARAM_SCALES else None
    )
    if resolved_scale is None:
        u_low = resolved_unit.lower()
        lo = (
            param_range[0]
            if param_range is not None and len(param_range) >= 2
            else None
        )
        hi = (
            param_range[1]
            if param_range is not None and len(param_range) >= 2
            else None
        )
        if vtype == "bool":
            resolved_scale = "boolean"
        elif is_beat_div_str:
            resolved_scale = "beat_division"
        elif choices or vtype == "str":
            if low == "ratio" or "ratio" in low:
                resolved_scale = "ratio_string"
            else:
                resolved_scale = "categorical"
        elif u_low == "hz":
            resolved_scale = "log_hz"
        elif u_low in ("db", "dbtp", "lufs"):
            resolved_scale = "db"
        elif u_low == "ms":
            resolved_scale = "time_ms"
        elif u_low in ("s", "sec", "seconds"):
            resolved_scale = "time_s"
        elif u_low in ("beats", "beat"):
            resolved_scale = "beat_division"
        elif u_low == "midi":
            resolved_scale = "midi_note"
        elif u_low == "q" or low in ("q", "q_factor", "resonance"):
            resolved_scale = "q_factor"
        elif low in ("curve", "slope") and vtype in ("float", "int"):
            resolved_scale = "curve"
        elif (
            lo is not None
            and hi is not None
            and float(lo) < 0.0
            and float(hi) > 0.0
            and abs(float(lo)) <= 1.05
            and abs(float(hi)) <= 1.05
        ) or low in ("pan", "pan_l", "pan_r", "balance", "bias", "skew"):
            resolved_scale = "bipolar_ratio"
        elif (
            lo is not None
            and hi is not None
            and abs(float(lo)) < 1e-6
            and abs(float(hi) - 1.0) < 1e-6
        ) or low in (
            "mix",
            "wet",
            "dry",
            "dry_wet",
            "depth",
            "amount",
            "sustain",
            "morph",
            "probability",
            "damping",
            "feedback",
            "strength",
            "sensitivity",
            "swing",
        ):
            resolved_scale = "normalized_0_1"
        elif u_low == "ratio" or low == "ratio":
            resolved_scale = "ratio"
        else:
            resolved_scale = "linear"

    # 3. Resolve description
    resolved_desc = (
        description.strip()
        if isinstance(description, str) and description.strip()
        else None
    )
    if resolved_desc is None:
        label = name.replace("_", " ").strip().capitalize()
        if resolved_unit and resolved_unit != "none":
            resolved_desc = f"{label} ({resolved_unit})"
        else:
            resolved_desc = f"{label} parameter"

    return resolved_unit, resolved_scale, vtype, resolved_desc
