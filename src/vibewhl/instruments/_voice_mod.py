"""Shared per-voice modulation matrix, LFO/envelope evaluators, and voice allocation helpers.

Used across Python and Faust synthesis engines to provide consistent:
- Poly / Mono / Legato / Retrigger voice allocation and portamento glide (`glide_ms`)
- Dual LFOs (sine, tri, saw, square, s&h) and auxiliary ADSR envelopes
- Declarative `SynthModRoute` evaluation including native MPE `pressure` and `timbre` sources
- Tempo-synced note duration parsing for rhythmic granular / modulation timing
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.timeline import NoteEvent, Timeline


@dataclass(frozen=True)
class SynthModRoute:
    """Declarative modulation matrix route shared across synthesizers.

    Attributes:
        source: Modulation source name (e.g. ``"velocity"``, ``"keytrack"``,
            ``"filter_env"``, ``"lfo1"``, ``"lfo2"``, ``"cc1"``, ``"cc74"``,
            ``"pressure"``, ``"timbre"``).
        target: Modulation destination name (e.g. ``"pitch"``, ``"pw"``,
            ``"cutoff"``, ``"resonance"``, ``"op2_level"``).
        amount: Bipolar modulation depth (typically ``-1.0..1.0``).
        via: Optional secondary scaling source (e.g. ``"cc1"`` for mod-wheel
            scaled LFO vibrato).
    """

    source: str
    target: str
    amount: float = 0.0
    via: str | None = None


VoiceMode = Literal["poly", "mono", "legato", "retrigger"]
VALID_VOICE_MODES: tuple[str, ...] = ("poly", "mono", "legato", "retrigger")
VALID_VOICE_LFO_WAVEFORMS: tuple[str, ...] = ("sine", "tri", "saw", "square", "sh")

_NOTE_VALUE_BEATS: dict[str, float] = {
    "1/1": 4.0,
    "1/2": 2.0,
    "1/4": 1.0,
    "1/8": 0.5,
    "1/16": 0.25,
    "1/32": 0.125,
    "1/64": 0.0625,
    "2/1": 8.0,
}


def validate_voice_mode(voice_mode: str) -> VoiceMode:
    """Validate and normalize ``voice_mode`` to one of ``poly|mono|legato|retrigger``."""
    mode = str(voice_mode).strip().lower()
    if mode not in VALID_VOICE_MODES:
        raise ValueError(
            f"Unsupported voice_mode '{voice_mode}'. Valid: {VALID_VOICE_MODES}"
        )
    return mode  # type: ignore[return-value]


def resolve_tempo_sync_beats(note_spec: str) -> float:
    """Parse a musical note subdivision (e.g. ``'1/8'``, ``'1/16.'``, ``'1/8t'``) into beats."""
    raw = str(note_spec).strip().lower()
    if not raw:
        raise ValueError("Tempo-sync note value cannot be empty.")
    mult = 1.0
    if raw.endswith("."):
        mult = 1.5
        raw = raw[:-1]
    elif raw.endswith("t"):
        mult = 2.0 / 3.0
        raw = raw[:-1]
    if raw in _NOTE_VALUE_BEATS:
        return _NOTE_VALUE_BEATS[raw] * mult
    if "/" in raw:
        num_s, den_s = raw.split("/", 1)
        num = float(num_s)
        den = float(den_s)
        if num > 0.0 and den > 0.0:
            return (4.0 * num / den) * mult
    raise ValueError(
        f"Unsupported tempo-sync note value '{note_spec}'. "
        "Expected e.g. '1/4', '1/8', '1/16', '1/8.', or '1/8t'."
    )


def allocate_voices(
    notes: Sequence[NoteEvent],
    *,
    voice_mode: str = "poly",
    glide_ms: float = 0.0,
) -> list[tuple[NoteEvent, float | None, bool]]:
    """Apply ``poly`` / ``mono`` / ``legato`` / ``retrigger`` voice allocation per channel.

    Returns a chronologically sorted list of ``(note, prev_pitch_for_glide, is_legato_tie)``:
    - In ``poly`` mode, notes are preserved without stealing; ``prev_pitch_for_glide`` is
      populated when ``glide_ms > 0`` or ``note.slide`` / ``note.porta`` is set.
    - In ``mono`` / ``legato`` / ``retrigger`` modes, overlapping notes on the same MIDI
      channel truncate the earlier note at the new note's start beat (strict monophony).
    - In ``legato`` mode, ``is_legato_tie`` is ``True`` on overlapping transitions and
      portamento glide engages only across overlapped transitions.
    - In ``retrigger`` mode, ``is_legato_tie`` is always ``False`` so envelopes retrigger.
    """
    mode = validate_voice_mode(voice_mode)
    g_ms = max(0.0, float(glide_ms))
    ordered = sorted(notes, key=lambda n: (n.start_beat, n.pitch))
    if not ordered:
        return []

    if mode == "poly":
        prev_by_ch: dict[int, float] = {}
        out: list[tuple[NoteEvent, float | None, bool]] = []
        for note in ordered:
            ch = int(note.channel)
            prev_p = prev_by_ch.get(ch)
            use_glide = prev_p is not None and (g_ms > 1e-3 or note.slide or note.porta)
            adj = (
                note.model_copy(update={"porta": True})
                if (use_glide and not note.slide and not note.porta)
                else note
            )
            out.append((adj, prev_p if use_glide else None, False))
            prev_by_ch[ch] = float(note.pitch)
        return out

    # Monophonic family: group by channel, truncate overlaps, tag legato/glide
    by_ch: dict[int, list[NoteEvent]] = {}
    for note in ordered:
        by_ch.setdefault(int(note.channel), []).append(note)

    allocated: list[tuple[NoteEvent, float | None, bool]] = []
    for ch_notes in by_ch.values():
        prev_end = -1.0
        prev_pitch: float | None = None
        for idx, note in enumerate(ch_notes):
            next_start = (
                ch_notes[idx + 1].start_beat if idx + 1 < len(ch_notes) else None
            )
            eff_dur = float(note.duration_beats)
            if next_start is not None and note.start_beat + eff_dur > next_start:
                eff_dur = max(1e-4, next_start - note.start_beat)
            overlapped = prev_pitch is not None and note.start_beat < prev_end - 1e-6
            is_tie = overlapped and mode in ("mono", "legato")

            if mode == "legato":
                should_glide = prev_pitch is not None and (
                    (overlapped and g_ms > 1e-3) or note.slide or note.porta
                )
            else:
                should_glide = prev_pitch is not None and (
                    g_ms > 1e-3 or note.slide or note.porta
                )

            adj = note.model_copy(
                update={
                    "duration_beats": eff_dur,
                    "porta": True if should_glide else note.porta,
                }
            )
            allocated.append((adj, prev_pitch if should_glide else None, is_tie))
            prev_end = note.start_beat + float(note.duration_beats)
            prev_pitch = float(note.pitch)

    allocated.sort(key=lambda item: (item[0].start_beat, item[0].pitch))
    return allocated


def build_glide_semitones_ms(
    prev_pitch: float | None,
    cur_pitch: float,
    glide_ms: float,
    voice_len: int,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray | None:
    """Return a smooth portamento pitch-offset curve in semitones decaying to 0 over ``glide_ms``."""
    if prev_pitch is None or voice_len <= 0:
        return None
    delta = float(prev_pitch) - float(cur_pitch)
    if abs(delta) < 1e-4:
        return None
    g_ms = max(0.0, float(glide_ms))
    if g_ms <= 1e-3:
        return None
    g_samples = max(1, min(voice_len, round(g_ms * 0.001 * sample_rate)))
    curve = np.zeros(voice_len, dtype=np.float32)
    t = np.linspace(0.0, 1.0, g_samples, dtype=np.float64)
    # Smooth half-cosine glide from delta to 0
    curve[:g_samples] = (delta * 0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
    return curve


def eval_voice_lfo(
    waveform: str,
    rate_hz: float,
    num_samples: int,
    *,
    phase: float = 0.0,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 0,
) -> np.ndarray:
    """Evaluate a bipolar ``[-1, 1]`` float32 LFO waveform of length ``num_samples``."""
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    wf = str(waveform).strip().lower()
    if wf not in VALID_VOICE_LFO_WAVEFORMS:
        raise ValueError(
            f"Unsupported LFO waveform '{waveform}'. Valid: {VALID_VOICE_LFO_WAVEFORMS}"
        )
    hz = max(0.001, float(rate_hz))
    t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    ph = (t * hz + float(phase)) % 1.0
    if wf == "sine":
        return np.sin(2.0 * np.pi * ph).astype(np.float32)
    if wf == "tri":
        return (1.0 - 4.0 * np.abs(ph - 0.5)).astype(np.float32)
    if wf == "saw":
        return (2.0 * ph - 1.0).astype(np.float32)
    if wf == "square":
        return np.where(ph < 0.5, 1.0, -1.0).astype(np.float32)
    # Sample-and-hold (deterministic per seed)
    step_idx = np.floor(t * hz + float(phase)).astype(np.int64)
    n_steps = int(step_idx[-1]) - int(step_idx[0]) + 2
    rng = np.random.default_rng(int(seed) + 7919)
    vals = rng.uniform(-1.0, 1.0, size=max(1, n_steps)).astype(np.float32)
    return vals[step_idx - int(step_idx[0])]


def eval_voice_adsr(
    note_n: int,
    voice_n: int,
    *,
    attack_s: float,
    decay_s: float,
    sustain: float,
    release_s: float,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Evaluate a smooth ``[0, 1]`` float32 ADSR envelope of length ``voice_n``."""
    if voice_n <= 0:
        return np.zeros(0, dtype=np.float32)
    env = np.zeros(voice_n, dtype=np.float32)
    att_n = max(1, round(max(0.0005, float(attack_s)) * sample_rate))
    dec_n = max(1, round(max(0.001, float(decay_s)) * sample_rate))
    rel_n = max(1, round(max(0.002, float(release_s)) * sample_rate))
    sus = float(np.clip(sustain, 0.0, 1.0))

    gate_end = min(voice_n, max(1, int(note_n)))
    a_end = min(gate_end, att_n)
    if a_end > 0:
        env[:a_end] = np.linspace(0.0, 1.0, a_end, dtype=np.float32)
    d_end = min(gate_end, a_end + dec_n)
    if d_end > a_end:
        t = np.linspace(0.0, 1.0, d_end - a_end, dtype=np.float32)
        env[a_end:d_end] = 1.0 - (1.0 - sus) * (1.0 - np.exp(-4.0 * t))
    if gate_end > d_end:
        env[d_end:gate_end] = sus

    rel_start = float(env[gate_end - 1]) if gate_end > 0 else 0.0
    r_end = min(voice_n, gate_end + rel_n)
    if r_end > gate_end and rel_start > 1e-6:
        t = np.linspace(0.0, 1.0, r_end - gate_end, dtype=np.float32)
        env[gate_end:r_end] = (rel_start * np.exp(-5.0 * t)).astype(np.float32)
    return env


def parse_mod_routes(
    routes: Sequence[SynthModRoute | Mapping[str, Any]] | None,
) -> tuple[SynthModRoute, ...]:
    """Normalize a sequence of ``SynthModRoute`` or dict specs into immutable routes."""
    if not routes:
        return ()
    out: list[SynthModRoute] = []
    for item in routes:
        if isinstance(item, SynthModRoute):
            out.append(
                SynthModRoute(
                    source=str(item.source).strip().lower(),
                    target=str(item.target).strip().lower(),
                    amount=float(item.amount),
                    via=(
                        str(item.via).strip().lower() if item.via is not None else None
                    ),
                )
            )
        elif isinstance(item, Mapping):
            out.append(
                SynthModRoute(
                    source=str(item["source"]).strip().lower(),
                    target=str(item["target"]).strip().lower(),
                    amount=float(item.get("amount", 0.0)),
                    via=(
                        str(item["via"]).strip().lower()
                        if item.get("via") is not None
                        else None
                    ),
                )
            )
        else:
            raise TypeError(
                f"mod_routes entries must be SynthModRoute or dict, got {type(item).__name__}"
            )
    return tuple(out)


def serialize_mod_routes(routes: Sequence[SynthModRoute]) -> list[dict[str, Any]]:
    """Serialize ``SynthModRoute`` entries to JSON-compatible dicts for presets."""
    out: list[dict[str, Any]] = []
    for r in routes:
        entry: dict[str, Any] = {
            "source": r.source,
            "target": r.target,
            "amount": float(r.amount),
        }
        if r.via is not None:
            entry["via"] = r.via
        out.append(entry)
    return out


_SOURCE_CANON: dict[str, str] = {
    "vel": "velocity",
    "velocity": "velocity",
    "key": "keytrack",
    "keytrack": "keytrack",
    "lfo1": "lfo1",
    "lfo2": "lfo2",
    "env": "aux_env",
    "aux_env": "aux_env",
    "env1": "aux_env",
    "filter_env": "aux_env",
    "amp_env": "amp_env",
    "pressure": "pressure",
    "aftertouch": "pressure",
    "timbre": "timbre",
    "slide": "timbre",
    "cc1": "cc1",
    "mod_wheel": "cc1",
    "cc74": "cc74",
    "brightness": "cc74",
    "cc11": "cc11",
    "expression": "cc11",
}


def evaluate_voice_mod_matrix(
    routes: Sequence[SynthModRoute],
    *,
    num_samples: int,
    note_n: int,
    velocity: float,
    pitch_midi: int,
    lfo1_rate: float = 4.0,
    lfo1_waveform: str = "sine",
    lfo2_rate: float = 0.8,
    lfo2_waveform: str = "tri",
    aux_attack_s: float = 0.01,
    aux_decay_s: float = 0.25,
    aux_sustain: float = 0.0,
    aux_release_s: float = 0.2,
    amp_env: np.ndarray | None = None,
    pressure_curve: np.ndarray | None = None,
    timbre_curve: np.ndarray | None = None,
    cc1_curve: np.ndarray | None = None,
    cc74_curve: np.ndarray | None = None,
    cc11_curve: np.ndarray | None = None,
    seed: int = 0,
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, np.ndarray]:
    """Evaluate per-voice modulation routes into ``{target: float32[num_samples]}`` offsets."""
    if not routes or num_samples <= 0:
        return {}

    cache: dict[str, np.ndarray] = {}
    keytrack_val = float(np.clip((float(pitch_midi) - 60.0) / 36.0, -1.0, 1.0))

    def _fit(arr: np.ndarray | None, default: float) -> np.ndarray:
        if arr is None or arr.size == 0:
            return np.full(num_samples, default, dtype=np.float32)
        if arr.size >= num_samples:
            return arr[:num_samples].astype(np.float32, copy=False)
        return np.pad(
            arr.astype(np.float32, copy=False),
            (0, num_samples - arr.size),
            mode="edge",
        )

    def _get_source(raw_name: str) -> np.ndarray:
        canon = _SOURCE_CANON.get(raw_name.strip().lower(), raw_name.strip().lower())
        if canon in cache:
            return cache[canon]
        if canon == "lfo1":
            val = eval_voice_lfo(
                lfo1_waveform,
                lfo1_rate,
                num_samples,
                sample_rate=sample_rate,
                seed=seed,
            )
        elif canon == "lfo2":
            val = eval_voice_lfo(
                lfo2_waveform,
                lfo2_rate,
                num_samples,
                sample_rate=sample_rate,
                seed=seed + 131,
            )
        elif canon == "aux_env":
            val = eval_voice_adsr(
                note_n,
                num_samples,
                attack_s=aux_attack_s,
                decay_s=aux_decay_s,
                sustain=aux_sustain,
                release_s=aux_release_s,
                sample_rate=sample_rate,
            )
        elif canon == "amp_env":
            val = _fit(amp_env, 1.0)
        elif canon == "velocity":
            val = np.full(
                num_samples, float(np.clip(velocity, 0.0, 1.0)), dtype=np.float32
            )
        elif canon == "keytrack":
            val = np.full(num_samples, keytrack_val, dtype=np.float32)
        elif canon == "pressure":
            val = _fit(pressure_curve, 0.0)
        elif canon == "timbre":
            val = _fit(timbre_curve, 0.5) * 2.0 - 1.0
        elif canon == "cc1":
            val = _fit(cc1_curve, 0.0)
        elif canon == "cc74":
            val = _fit(cc74_curve, 0.5) * 2.0 - 1.0
        elif canon == "cc11":
            val = _fit(cc11_curve, 1.0)
        else:
            val = np.zeros(num_samples, dtype=np.float32)
        cache[canon] = val
        return val

    offsets: dict[str, np.ndarray] = {}
    for route in routes:
        if abs(route.amount) <= 1e-6:
            continue
        sig = _get_source(route.source)
        if route.via is not None:
            sig = sig * _get_source(route.via)
        contrib = sig * np.float32(route.amount)
        tgt = route.target.strip().lower()
        if tgt in offsets:
            offsets[tgt] = offsets[tgt] + contrib
        else:
            offsets[tgt] = contrib.copy()
    return offsets


def compute_tempo_synced_grain_params(
    tl: Timeline,
    *,
    grain_rate_note: str | None = None,
    grain_size_note: str | None = None,
    default_density: float = 18.0,
    default_grain_ms: float = 65.0,
) -> tuple[float, float]:
    """Resolve ``(density_grains_per_s, grain_ms)`` honoring optional tempo-sync note specs."""
    bpm = max(20.0, float(getattr(tl, "bpm", 120.0)))
    sec_per_beat = 60.0 / bpm
    density = float(default_density)
    grain_ms = float(default_grain_ms)
    if grain_rate_note is not None:
        beats = resolve_tempo_sync_beats(grain_rate_note)
        period_s = max(0.005, beats * sec_per_beat)
        density = float(np.clip(1.0 / period_s, 0.5, 200.0))
    if grain_size_note is not None:
        beats = resolve_tempo_sync_beats(grain_size_note)
        grain_ms = float(np.clip(beats * sec_per_beat * 1000.0, 2.0, 1000.0))
    return density, grain_ms


def _unused_math_keep() -> float:
    return math.pi
