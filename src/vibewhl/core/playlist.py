"""Hybrid FL-inspired Playlist: Clips, Sections lane, and Chord Lane (ADR 0008).

Clean-room implementation: a Playlist lane is always bound to a named Track
(1 Track = 1 Stem invariant), PatternClips reference shared Patterns, and
`follow_chords` re-pitches notes non-destructively at expansion time
(nearest chord tone, ties down, gaps pass through unchanged).
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np

from vibewhl.core.automation import (
    AutomationLane,
    apply_gain_db_curve,
    apply_pan_curve,
)
from vibewhl.core.buffer import (
    SAMPLE_RATE,
    AudioBuffer,
    FadeCurve,
    _crossfade_ramps,
    _fade_ramp,
    _validate_fade_curve,
    _validate_finite_float,
)
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
    VibewhlDeprecationWarning,
)
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.pattern import Pattern, slice_notes_to_window
from vibewhl.core.timeline import (
    AftertouchEvent,
    CCEvent,
    NoteEvent,
    NoteExpression,
    PitchBendEvent,
    PolyAftertouchEvent,
    Timeline,
)
from vibewhl.core.warp import (
    WarpMarker,
    apply_warp_markers,
    build_tempo_sync_markers,
    pitch_shift_buffer,
    pitch_shift_buffer_curve,
    rebase_warp_markers,
    time_stretch_buffer,
    validate_warp_mode,
)
from vibewhl.theory.groove import GrooveTemplate, apply_groove
from vibewhl.theory.harmony import Chord, Key
from vibewhl.theory.meter import MeterMap

if TYPE_CHECKING:
    from vibewhl.instruments._tuning import TuningProtocol


class Clip:
    """Base marker for playlist clips (PatternClip / AudioClip / AutomationClip)."""

    start_beat: float
    mute: bool

    @property
    def end_beat(self) -> float:  # overridden per subclass / via effective length
        return float(self.start_beat)


@runtime_checkable
class ClipFXProtocol(Protocol):
    """Minimal Layer 1 protocol for per-clip FX processors (avoids core -> fx import)."""

    def process(self, buf: AudioBuffer, *args: Any, **kwargs: Any) -> AudioBuffer: ...


def _eval_clip_envelope(
    lane: AutomationLane,
    clip_tl: Timeline,
    total_samples: int,
    loop_cycle_samples: int | None,
    *,
    loop_crossfade_ms: float = 0.0,
) -> np.ndarray:
    """Evaluate a clip-relative AutomationLane, tiling across loop cycles with optional wrap smoothing."""
    if loop_cycle_samples is not None and 0 < loop_cycle_samples < total_samples:
        cycle = lane.evaluate(clip_tl, loop_cycle_samples).astype(
            np.float64, copy=False
        )
        reps = (total_samples + loop_cycle_samples - 1) // loop_cycle_samples
        tiled = np.tile(cycle, reps)[:total_samples].copy()
        xfade = min(
            round(max(0.0, float(loop_crossfade_ms)) * SAMPLE_RATE / 1000.0),
            loop_cycle_samples // 2,
        )
        if xfade >= 2 and abs(float(cycle[-1]) - float(cycle[0])) > 1e-9:
            half_l = xfade // 2
            half_r = xfade - half_l
            # Smooth cosine interpolation across each loop wrap boundary k * loop_cycle_samples
            t_ramp = 0.5 * (
                1.0 - np.cos(np.linspace(0.0, math.pi, xfade, dtype=np.float64))
            )
            pos = loop_cycle_samples
            while pos < total_samples:
                s0 = max(0, pos - half_l)
                s1 = min(total_samples, pos + half_r)
                span = s1 - s0
                if span >= 2:
                    v0 = float(tiled[s0])
                    v1 = float(tiled[s1 - 1])
                    if span == xfade:
                        tiled[s0:s1] = v0 + (v1 - v0) * t_ramp
                    else:
                        sub_ramp = 0.5 * (
                            1.0
                            - np.cos(np.linspace(0.0, math.pi, span, dtype=np.float64))
                        )
                        tiled[s0:s1] = v0 + (v1 - v0) * sub_ramp
                pos += loop_cycle_samples
        return tiled
    return lane.evaluate(clip_tl, total_samples)


def _validate_start(name: str, value: float) -> float:
    v = float(value)
    if v < 0:
        raise ParameterValidationError(f"{name} must be >= 0, got {v}")
    return v


KeyMode = Literal["snap", "transpose"]
_VALID_KEY_MODES: tuple[str, ...] = ("snap", "transpose")


def _validate_key_mode(mode: str) -> KeyMode:
    norm = str(mode).strip().lower()
    if norm not in _VALID_KEY_MODES:
        valid = ", ".join(_VALID_KEY_MODES)
        raise ParameterValidationError(
            f"Unknown key_mode {mode!r}. Valid modes: {valid}"
        )
    return norm  # type: ignore[return-value]


@dataclass
class PatternClip(Clip):
    """A placed instance of a reusable Pattern (shared unless cloned by the caller)."""

    pattern: Pattern
    start_beat: float
    length_beats: float | None = None
    offset_beats: float = 0.0
    transpose: int = 0
    gain_db: float = 0.0
    mute: bool = False
    follow_chords: bool = False
    follow_key: bool = False
    key_mode: KeyMode = "snap"
    seed: int = 0
    track_lane: str | None = None
    groove: str | GrooveTemplate | None = None
    groove_amount: float = 1.0
    groove_quantize: float = 0.0
    midi_fx: MidiFXChain | None = None

    if TYPE_CHECKING:

        def __init__(
            self,
            pattern: Pattern | list[NoteEvent],
            start_beat: float,
            length_beats: float | None = None,
            offset_beats: float = 0.0,
            transpose: int = 0,
            gain_db: float = 0.0,
            mute: bool = False,
            follow_chords: bool = False,
            follow_key: bool = False,
            key_mode: KeyMode = "snap",
            seed: int = 0,
            track_lane: str | None = None,
            groove: str | GrooveTemplate | None = None,
            groove_amount: float = 1.0,
            groove_quantize: float = 0.0,
            midi_fx: MidiFXChain | None = None,
        ) -> None: ...

    def __post_init__(self) -> None:
        self.start_beat = _validate_start("PatternClip.start_beat", self.start_beat)
        self.key_mode = _validate_key_mode(self.key_mode)
        if isinstance(self.pattern, (list, tuple)):
            self.pattern = Pattern(notes=list(self.pattern))
        if self.length_beats is not None and float(self.length_beats) <= 0:
            raise ParameterValidationError(
                f"PatternClip.length_beats must be > 0, got {self.length_beats}"
            )
        if float(self.offset_beats) < 0:
            raise ParameterValidationError(
                f"PatternClip.offset_beats must be >= 0, got {self.offset_beats}"
            )
        if self.groove is not None and not isinstance(
            self.groove, (str, GrooveTemplate)
        ):
            raise TypeValidationError(
                f"PatternClip.groove must be a groove name (str), GrooveTemplate, or None, "
                f"got {type(self.groove).__name__}",
                expected_type="str | GrooveTemplate | None",
                actual_type=type(self.groove).__name__,
            )
        if isinstance(self.groove, str) and not self.groove.strip():
            raise ParameterValidationError(
                "PatternClip.groove string name must be non-empty",
                parameter="PatternClip.groove",
                value=self.groove,
            )
        self.groove_amount = _validate_finite_float(
            "PatternClip.groove_amount",
            self.groove_amount,
            min_value=0.0,
            max_value=1.3,
        )
        self.groove_quantize = _validate_finite_float(
            "PatternClip.groove_quantize",
            self.groove_quantize,
            min_value=0.0,
            max_value=1.0,
        )

    @property
    def effective_length_beats(self) -> float:
        if self.length_beats is not None:
            return float(self.length_beats)
        return max(0.0, float(self.pattern.end_beat) - float(self.offset_beats))

    @property
    def end_beat(self) -> float:
        return float(self.start_beat) + self.effective_length_beats


def _seconds_to_beats(timeline: Timeline, seconds: float) -> float:
    """Invert Timeline.beats_to_seconds (monotonic; binary search)."""
    if seconds <= 0:
        return 0.0
    if not timeline.tempo_points:
        return seconds / timeline.seconds_per_beat
    lo, hi = 0.0, max(1.0, seconds / timeline.seconds_per_beat * 4.0)
    while timeline.beats_to_seconds(hi) < seconds:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if timeline.beats_to_seconds(mid) < seconds:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


_MAX_WARP_SAMPLES: int = (
    SAMPLE_RATE * 1800
)  # 30 minutes at 48 kHz (~659 MiB stereo float32)
WarpMode = Literal["beats", "tones", "texture", "complex", "complex_pro", "repitch"]


def _validate_warp_markers(
    markers: list[tuple[float, float]],
    *,
    label: str = "AudioClip warp_markers",
) -> tuple[np.ndarray, np.ndarray]:
    if len(markers) < 2:
        raise ParameterValidationError(f"{label} requires at least 2 points")
    src_times = np.array([m[0] for m in markers], dtype=np.float64)
    dst_vals = np.array([m[1] for m in markers], dtype=np.float64)
    if not (np.all(np.isfinite(src_times)) and np.all(np.isfinite(dst_vals))):
        raise ParameterValidationError(f"{label} must contain only finite timestamps")
    if (
        src_times[0] < 0
        or dst_vals[0] < 0
        or np.any(np.diff(dst_vals) <= 0)
        or np.any(np.diff(src_times) < 0)
    ):
        raise ParameterValidationError(
            f"{label} must be non-negative and increasing in source and destination time"
        )
    return src_times, dst_vals


def _build_piecewise_rate_curve(
    src_times: np.ndarray,
    dst_vals: np.ndarray,
    num_samples: int,
    start_sample: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(t_src, dst_slope)`` per sample for piecewise-linear ``src_times -> dst_vals``."""
    t_src = (start_sample + np.arange(num_samples, dtype=np.float64)) / SAMPLE_RATE
    seg_idx = np.searchsorted(src_times, t_src, side="right") - 1
    seg_idx = np.clip(seg_idx, 0, len(src_times) - 2)
    d_src = np.maximum(np.diff(src_times), 1e-12)
    d_dst = np.maximum(np.diff(dst_vals), 1e-12)
    slopes = d_dst / d_src
    return t_src, slopes[seg_idx]


def _apply_warp(
    buf: AudioBuffer,
    markers: list[tuple[float, float]],
    *,
    mode: str = "complex",
    warp_mode: WarpMode | None = None,
) -> AudioBuffer:
    """Single-pass stereo-linked time warp for raw `(source_sec, dest_sec)` markers."""
    _src_times, dst_times = _validate_warp_markers(
        markers, label="AudioClip warp_markers"
    )
    out_len = round(float(dst_times[-1]) * SAMPLE_RATE)
    if out_len <= 0:
        return AudioBuffer.silence(0)
    if out_len > _MAX_WARP_SAMPLES:
        raise ParameterValidationError(
            f"AudioClip warp output length ({out_len} samples / "
            f"{out_len / SAMPLE_RATE:.1f}s) exceeds maximum allowed limit "
            f"({_MAX_WARP_SAMPLES} samples / {_MAX_WARP_SAMPLES / SAMPLE_RATE:.1f}s)"
        )
    if buf.num_samples == 0:
        return AudioBuffer.silence(out_len)
    eff_mode = warp_mode if warp_mode is not None else mode
    return apply_warp_markers(buf, markers, mode=eff_mode)


def _apply_beat_warp(
    buf: AudioBuffer,
    markers: list[tuple[float, float]],
    *,
    start_beat: float,
    timeline: Timeline,
    warp_mode: str = "complex",
) -> AudioBuffer:
    """Single-pass stereo-linked beat-anchored warp resolved against ``timeline``."""
    src_times, dst_beats = _validate_warp_markers(
        markers, label="AudioClip beat_warp_markers"
    )
    clip_start_sample = timeline.beats_to_samples(float(start_beat))
    out_len = (
        timeline.beats_to_samples(float(start_beat) + float(dst_beats[-1]))
        - clip_start_sample
    )
    if out_len <= 0:
        return AudioBuffer.silence(0)
    if out_len > _MAX_WARP_SAMPLES:
        raise ParameterValidationError(
            f"AudioClip warp output length ({out_len} samples / "
            f"{out_len / SAMPLE_RATE:.1f}s) exceeds maximum allowed limit "
            f"({_MAX_WARP_SAMPLES} samples / {_MAX_WARP_SAMPLES / SAMPLE_RATE:.1f}s)"
        )
    if buf.num_samples == 0:
        return AudioBuffer.silence(out_len)

    s0 = max(0, min(buf.num_samples, round(float(src_times[0]) * SAMPLE_RATE)))
    s1 = max(s0, min(buf.num_samples, round(float(src_times[-1]) * SAMPLE_RATE)))
    d0 = max(
        0,
        min(
            out_len,
            timeline.beats_to_samples(float(start_beat) + float(dst_beats[0]))
            - clip_start_sample,
        ),
    )
    active_len = out_len - d0
    if s1 <= s0 or active_len <= 0:
        return AudioBuffer.silence(out_len)

    piece = AudioBuffer(buf.data[:, s0:s1].copy())
    t_src, db_dt_src = _build_piecewise_rate_curve(
        src_times, dst_beats, piece.num_samples, s0
    )
    rel_beats = np.interp(t_src, src_times, dst_beats)
    abs_beats = float(start_beat) + rel_beats
    bpm_curve = timeline.bpm_at_beats_array(abs_beats)
    stretch_curve = (bpm_curve / 60.0) / np.maximum(db_dt_src, 1e-9)

    from vibewhl.core.dsp import time_stretch

    warped = time_stretch(piece, rate=stretch_curve, mode=warp_mode).pad_or_trim(
        active_len
    )
    if d0 == 0:
        return warped
    out = np.zeros((2, out_len), dtype=np.float32)
    out[:, d0 : d0 + active_len] = warped.data
    return AudioBuffer(out)


OverlapMode = Literal["crossfade", "sum"]
_VALID_OVERLAP_MODES: frozenset[str] = frozenset({"crossfade", "sum"})


def _validate_overlap_mode(mode: str) -> OverlapMode:
    if mode not in _VALID_OVERLAP_MODES:
        valid = ", ".join(sorted(_VALID_OVERLAP_MODES))
        raise ParameterValidationError(
            f"Invalid overlap_mode {mode!r}; expected one of: {valid}"
        )
    return mode  # type: ignore[return-value]


def _tile_loop_region(
    seg: AudioBuffer,
    target_samples: int,
    loop_crossfade_ms: float,
    *,
    post_handle: np.ndarray | None = None,
) -> AudioBuffer:
    """Tile `seg` to fill `target_samples` advancing by exact nominal period `seg.num_samples`.

    - When ``loop_crossfade_ms <= 0.0``: exact hard-cut tiling.
    - When ``post_handle`` (source audio immediately after loop end) is available:
      crossfades the post-loop handle into the start of each subsequent cycle using
      equal-power ramps while preserving exact period ``src_len``.
    - When full-source (no ``post_handle``): applies a symmetric seam micro-fade of
      width ``xfade`` centered on each loop boundary while preserving exact period ``src_len``.
    """
    if target_samples <= 0:
        return AudioBuffer.silence(0)
    src_len = seg.num_samples
    if src_len <= 0:
        return AudioBuffer.silence(target_samples)
    if target_samples <= src_len:
        return seg.pad_or_trim(target_samples)

    xfade = min(
        round(max(0.0, float(loop_crossfade_ms)) * SAMPLE_RATE / 1000.0),
        src_len // 2,
    )
    if xfade <= 0:
        reps = (target_samples + src_len - 1) // src_len
        tiled = np.tile(seg.data, (1, reps))[:, :target_samples]
        return AudioBuffer._from_trusted(tiled.copy())

    reps = (target_samples + src_len - 1) // src_len
    out = np.tile(seg.data, (1, reps))[:, :target_samples].astype(np.float32, copy=True)

    handle_len = (
        int(post_handle.shape[1])
        if post_handle is not None and post_handle.ndim == 2
        else 0
    )
    if post_handle is not None and handle_len >= 2:
        ov_full = min(xfade, handle_len)
        fade_out_ramp, fade_in_ramp = _crossfade_ramps(ov_full, "equal_power")
        handle_slice = post_handle[:, :ov_full].astype(np.float32, copy=False)
        pos = src_len
        while pos < target_samples:
            ov = min(ov_full, target_samples - pos)
            out[:, pos : pos + ov] = (
                handle_slice[:, :ov] * fade_out_ramp[np.newaxis, :ov]
                + seg.data[:, :ov] * fade_in_ramp[np.newaxis, :ov]
            )
            pos += src_len
    else:
        # Full-source loop: symmetric cosine micro-fade of total width `xfade` centered at `k * src_len`
        half_l = max(1, xfade // 2)
        half_r = max(1, xfade - half_l)
        u_out = np.linspace(0.0, math.pi, half_l, dtype=np.float64)
        u_in = np.linspace(0.0, math.pi, half_r, dtype=np.float64)
        ramp_out = (0.5 * (1.0 + np.cos(u_out))).astype(np.float32)[np.newaxis, :]
        ramp_in = (0.5 * (1.0 - np.cos(u_in))).astype(np.float32)[np.newaxis, :]
        ramp_out[0, -1] = np.float32(0.0)
        ramp_in[0, 0] = np.float32(0.0)
        pos = src_len
        while pos < target_samples:
            l0 = max(0, pos - half_l)
            l_len = pos - l0
            if l_len > 0:
                out[:, l0:pos] *= ramp_out[:, half_l - l_len :]
            r1 = min(target_samples, pos + half_r)
            r_len = r1 - pos
            if r_len > 0:
                out[:, pos:r1] *= ramp_in[:, :r_len]
            pos += src_len
    return AudioBuffer(out)


@dataclass
class AudioClip(Clip):
    """A placed audio segment with trim, fades/declick, gain, pan, loop, elastic warp, and pitch/formant controls.

    ``stretch_rate`` follows ``instruments.sampler.time_stretch`` semantics:
    ``> 1.0`` plays faster (shorter, pitch-preserving). ``warp_markers``
    (when given) replace stretch with a piecewise-linear time remap; markers
    may be ``(source_sec, dest_sec)`` tuples (default) or beat-anchored
    :class:`~vibewhl.core.warp.WarpMarker` instances (or ``warp_units="beats"``).
    For tempo-locked warping, set ``source_bpm`` + ``tempo_sync=True`` /
    ``follow_tempo=True`` and/or ``beat_warp_markers=[(source_sec, dest_beat), ...]``.
    ``length_beats`` (optional) pads/trims the rendered segment to that
    musical length, or tiles the loop region when ``loop=True``.
    ``pitch_semitones`` applies non-destructive pitch shifting via
    ``pedalboard.PitchShift`` while preserving segment duration.
    Fade/declick: a zero fade becomes a 1 ms micro-fade when ``declick=True``;
    with ``declick=False`` a zero fade is truly zero. ``fade_curve`` selects
    the fade ramp shape (``"cosine"``, ``"linear"``, ``"equal_power"``, ``"exp"``).
    """

    source: AudioBuffer | str | Path
    start_beat: float
    trim_start_sec: float = 0.0
    trim_end_sec: float | None = None
    gain_db: float = 0.0
    pan: float = 0.0
    fade_in_ms: float = 2.0
    fade_out_ms: float = 4.0
    declick: bool = True
    stretch_rate: float = 1.0
    reverse: bool = False
    warp_markers: list[tuple[float, float]] | None = None
    mute: bool = False
    length_beats: float | None = None
    loop: bool = False
    loop_start_beats: float | None = None
    loop_end_beats: float | None = None
    loop_crossfade_ms: float = 2.0
    pitch_semitones: float = 0.0
    fade_curve: FadeCurve = "cosine"
    source_bpm: float | None = None
    tempo_sync: bool = False
    beat_warp_markers: list[tuple[float, float]] | None = None
    follow_tempo: bool = False
    warp_mode: str = "complex"
    transpose_semitones: float = 0.0
    detune_cents: float = 0.0
    formant_shift: float | None = None
    warp_units: Literal["seconds", "beats"] = "seconds"
    fx: ClipFXProtocol | Callable[[AudioBuffer], AudioBuffer] | None = None
    fx_tail_sec: float = 0.0
    gain_envelope: AutomationLane | None = None
    pan_envelope: AutomationLane | None = None
    pitch_envelope: AutomationLane | None = None
    fx_envelopes: dict[int | str, dict[str, AutomationLane]] | None = None
    pitch_map: Any | None = None
    phase_invert: bool = False
    groove: str | GrooveTemplate | None = None
    groove_timing_amount: float = 1.0
    groove_velocity_amount: float = 0.0
    groove_quantize_amount: float = 1.0
    source_path: str | None = field(default=None, init=False, repr=False)

    if TYPE_CHECKING:

        def __init__(
            self,
            source: AudioBuffer | str | Path,
            start_beat: float,
            trim_start_sec: float = 0.0,
            trim_end_sec: float | None = None,
            gain_db: float = 0.0,
            pan: float = 0.0,
            fade_in_ms: float = 2.0,
            fade_out_ms: float = 4.0,
            declick: bool = True,
            stretch_rate: float = 1.0,
            reverse: bool = False,
            warp_markers: Sequence[tuple[float, float] | WarpMarker] | None = None,
            mute: bool = False,
            length_beats: float | None = None,
            loop: bool = False,
            loop_start_beats: float | None = None,
            loop_end_beats: float | None = None,
            loop_crossfade_ms: float = 2.0,
            pitch_semitones: float = 0.0,
            fade_curve: FadeCurve = "cosine",
            source_bpm: float | None = None,
            tempo_sync: bool = False,
            beat_warp_markers: list[tuple[float, float]] | None = None,
            follow_tempo: bool = False,
            warp_mode: str = "complex",
            transpose_semitones: float = 0.0,
            detune_cents: float = 0.0,
            formant_shift: float | None = None,
            warp_units: Literal["seconds", "beats"] = "seconds",
            fx: ClipFXProtocol | Callable[[AudioBuffer], AudioBuffer] | None = None,
            fx_tail_sec: float = 0.0,
            gain_envelope: AutomationLane | None = None,
            pan_envelope: AutomationLane | None = None,
            pitch_envelope: AutomationLane | None = None,
            fx_envelopes: dict[int | str, dict[str, AutomationLane]] | None = None,
            pitch_map: Any | None = None,
            phase_invert: bool = False,
            groove: str | GrooveTemplate | None = None,
            groove_timing_amount: float = 1.0,
            groove_velocity_amount: float = 0.0,
            groove_quantize_amount: float = 1.0,
        ) -> None: ...

    def __post_init__(self) -> None:
        self.start_beat = _validate_start("AudioClip.start_beat", self.start_beat)
        if isinstance(self.source, (str, Path)):
            from vibewhl.core._asset_resolver import looks_like_filesystem_path
            from vibewhl.core._hooks import (
                get_asset_resolver_handlers,
                get_sample_library_handlers,
            )
            from vibewhl.core.errors import AssetNotFoundError

            raw_src = self.source
            resolve_asset, _, is_audit = get_asset_resolver_handlers()
            resolved = resolve_asset(
                raw_src,
                asset_type="audio",
                source_surface="AudioClip",
                must_exist=False,
            )
            if resolved is not None and resolved.is_file():
                self.source_path = str(raw_src)
                self.source = AudioBuffer.load_wav(resolved)
                if self.source_bpm is None:
                    _, _, parse_bpm_from_name = get_sample_library_handlers()
                    self.source_bpm = parse_bpm_from_name(resolved.stem)
            elif is_audit() and looks_like_filesystem_path(raw_src):
                self.source_path = str(raw_src)
                self.source = AudioBuffer.silence(256)
            else:
                load_sample, resolve_sample, _ = get_sample_library_handlers()
                try:
                    entry = resolve_sample(str(raw_src))
                    self.source = load_sample(entry.id)
                    if self.source_bpm is None and entry.bpm is not None:
                        self.source_bpm = entry.bpm
                except (KeyError, LookupError, FileNotFoundError, ValueError):
                    if looks_like_filesystem_path(raw_src):
                        raise AssetNotFoundError(
                            f"AudioClip asset file not found: '{raw_src}'",
                            path=str(raw_src),
                            hint=(
                                "Check the file path, set VIBEWHL_ASSET_DIRS, or run "
                                "`vibewhl relink` to locate moved assets."
                            ),
                            location="AudioClip",
                        ) from None
                    raise
        if float(self.trim_start_sec) < 0:
            raise ParameterValidationError(
                f"AudioClip.trim_start_sec must be >= 0, got {self.trim_start_sec}"
            )
        if self.trim_end_sec is not None and float(self.trim_end_sec) <= float(
            self.trim_start_sec
        ):
            raise ParameterValidationError(
                "AudioClip.trim_end_sec must be > trim_start_sec"
            )
        if float(self.stretch_rate) <= 0:
            raise ParameterValidationError(
                f"AudioClip.stretch_rate must be > 0, got {self.stretch_rate}"
            )
        if self.source_bpm is not None and float(self.source_bpm) <= 0:
            raise ParameterValidationError(
                f"AudioClip.source_bpm must be > 0, got {self.source_bpm}"
            )
        self.warp_mode = validate_warp_mode(self.warp_mode)
        if self.warp_units not in ("seconds", "beats"):
            raise ParameterValidationError(
                f"AudioClip.warp_units must be 'seconds' or 'beats', got {self.warp_units!r}"
            )
        if self.warp_markers is not None:
            has_beat_obj = any(isinstance(m, WarpMarker) for m in self.warp_markers)
            if has_beat_obj:
                self.warp_units = "beats"
            normalized: list[tuple[float, float]] = []
            for m in self.warp_markers:
                if isinstance(m, WarpMarker):
                    normalized.append((float(m.source_sec), float(m.dest_beat)))
                else:
                    a, b = m
                    normalized.append((float(a), float(b)))
            self.warp_markers = normalized  # type: ignore[assignment]
        if self.beat_warp_markers is not None:
            self.beat_warp_markers = [
                (float(a), float(b)) for a, b in self.beat_warp_markers
            ]
        if self.warp_markers is not None and self.beat_warp_markers is not None:
            raise ParameterValidationError(
                "AudioClip cannot specify both warp_markers and beat_warp_markers"
            )
        if self.follow_tempo and self.source_bpm is None and not self.beat_warp_markers:
            raise ParameterValidationError(
                "AudioClip with follow_tempo=True requires source_bpm or beat_warp_markers"
            )
        if float(self.fade_in_ms) < 0 or float(self.fade_out_ms) < 0:
            raise ParameterValidationError("AudioClip fades must be >= 0 ms")
        self.pitch_semitones = _validate_finite_float(
            "AudioClip.pitch_semitones", self.pitch_semitones
        )
        self.fade_curve = _validate_fade_curve(self.fade_curve)
        if self.loop_start_beats is not None:
            self.loop_start_beats = _validate_finite_float(
                "AudioClip.loop_start_beats", self.loop_start_beats, min_value=0.0
            )
        if self.loop_end_beats is not None:
            self.loop_end_beats = _validate_finite_float(
                "AudioClip.loop_end_beats", self.loop_end_beats, min_value=0.0
            )
            lo_beats = (
                self.loop_start_beats if self.loop_start_beats is not None else 0.0
            )
            if self.loop_end_beats <= lo_beats:
                raise ParameterValidationError(
                    f"AudioClip.loop_end_beats ({self.loop_end_beats}) must be > "
                    f"loop_start_beats ({lo_beats})"
                )
        self.loop_crossfade_ms = _validate_finite_float(
            "AudioClip.loop_crossfade_ms", self.loop_crossfade_ms, min_value=0.0
        )
        self.fx_tail_sec = _validate_finite_float(
            "AudioClip.fx_tail_sec", self.fx_tail_sec, min_value=0.0
        )
        if self.fx is not None and not (
            callable(getattr(self.fx, "process", None)) or callable(self.fx)
        ):
            raise TypeValidationError(
                f"AudioClip.fx must have a callable process(AudioBuffer) or be callable, "
                f"got {type(self.fx).__name__}"
            )
        if self.gain_envelope is not None and not isinstance(
            self.gain_envelope, AutomationLane
        ):
            raise TypeValidationError(
                f"AudioClip.gain_envelope must be an AutomationLane or None, "
                f"got {type(self.gain_envelope).__name__}"
            )
        if self.pan_envelope is not None and not isinstance(
            self.pan_envelope, AutomationLane
        ):
            raise TypeValidationError(
                f"AudioClip.pan_envelope must be an AutomationLane or None, "
                f"got {type(self.pan_envelope).__name__}"
            )
        if self.pitch_envelope is not None and not isinstance(
            self.pitch_envelope, AutomationLane
        ):
            raise TypeValidationError(
                f"AudioClip.pitch_envelope must be an AutomationLane or None, "
                f"got {type(self.pitch_envelope).__name__}"
            )
        if self.fx_envelopes is not None:
            if not isinstance(self.fx_envelopes, dict):
                raise TypeValidationError(
                    f"AudioClip.fx_envelopes must be a dict or None, "
                    f"got {type(self.fx_envelopes).__name__}"
                )
            for stage_key, param_map in self.fx_envelopes.items():
                if isinstance(stage_key, bool) or not isinstance(stage_key, (int, str)):
                    raise TypeValidationError(
                        f"AudioClip.fx_envelopes stage key must be int or str, "
                        f"got {type(stage_key).__name__}"
                    )
                if isinstance(stage_key, str) and not stage_key.strip():
                    raise ParameterValidationError(
                        "AudioClip.fx_envelopes string stage key must be non-empty"
                    )
                if not isinstance(param_map, dict):
                    raise TypeValidationError(
                        f"AudioClip.fx_envelopes[{stage_key!r}] must be a dict, "
                        f"got {type(param_map).__name__}"
                    )
                for param_name, lane in param_map.items():
                    if not isinstance(param_name, str) or not param_name.strip():
                        raise ParameterValidationError(
                            f"AudioClip.fx_envelopes[{stage_key!r}] param name must be a non-empty str"
                        )
                    if not isinstance(lane, AutomationLane):
                        raise TypeValidationError(
                            f"AudioClip.fx_envelopes[{stage_key!r}][{param_name!r}] must be an AutomationLane, "
                            f"got {type(lane).__name__}"
                        )
        if not isinstance(self.phase_invert, bool):
            raise ParameterValidationError(
                f"AudioClip.phase_invert must be a bool, got {self.phase_invert!r}",
                parameter="AudioClip.phase_invert",
                value=self.phase_invert,
            )
        if self.groove is not None and not isinstance(
            self.groove, (str, GrooveTemplate)
        ):
            raise TypeValidationError(
                f"AudioClip.groove must be a groove name (str), GrooveTemplate, or None, "
                f"got {type(self.groove).__name__}"
            )
        if isinstance(self.groove, str) and not self.groove.strip():
            raise ParameterValidationError(
                "AudioClip.groove string name must be non-empty"
            )
        self.groove_timing_amount = _validate_finite_float(
            "AudioClip.groove_timing_amount",
            self.groove_timing_amount,
            min_value=0.0,
            max_value=1.3,
        )
        self.groove_velocity_amount = _validate_finite_float(
            "AudioClip.groove_velocity_amount",
            self.groove_velocity_amount,
            min_value=0.0,
            max_value=1.3,
        )
        self.groove_quantize_amount = _validate_finite_float(
            "AudioClip.groove_quantize_amount",
            self.groove_quantize_amount,
            min_value=0.0,
            max_value=1.0,
        )

    def _effective_source_bpm(self) -> float | None:
        """Return effective source BPM for tempo_sync, inferring from length_beats if needed."""
        if self.source_bpm is not None:
            return float(self.source_bpm)
        if (
            self.tempo_sync
            and self.length_beats is not None
            and self._trimmed_seconds > 0.0
        ):
            return float(self.length_beats) * 60.0 / self._trimmed_seconds
        return None

    def _resolve_warp_markers_seconds(
        self, timeline: Timeline
    ) -> list[tuple[float, float]] | None:
        """Convert explicit ``warp_markers`` into clip-relative ``(source_sec, dest_sec)``."""
        if not self.warp_markers:
            return None
        if self.warp_units == "beats":
            start_b = float(self.start_beat)
            start_s = timeline.beats_to_seconds(start_b)
            return [
                (
                    float(m[0]),
                    float(timeline.beats_to_seconds(start_b + float(m[1])) - start_s),
                )
                for m in self.warp_markers
            ]
        return [(float(m[0]), float(m[1])) for m in self.warp_markers]

    @property
    def _is_beat_warped(self) -> bool:
        return bool(self.beat_warp_markers) or (
            bool(self.follow_tempo) and self.source_bpm is not None
        )

    def _resolved_beat_warp_markers(self) -> list[tuple[float, float]]:
        if self.beat_warp_markers:
            return list(self.beat_warp_markers)
        assert self.source_bpm is not None
        trimmed_sec = self._trimmed_seconds
        natural_beats = (
            trimmed_sec * (float(self.source_bpm) / 60.0) / float(self.stretch_rate)
        )
        return [(0.0, 0.0), (trimmed_sec, natural_beats)]

    @property
    def _trimmed_seconds(self) -> float:
        assert isinstance(self.source, AudioBuffer)
        start = round(float(self.trim_start_sec) * SAMPLE_RATE)
        end = (
            self.source.num_samples
            if self.trim_end_sec is None
            else round(float(self.trim_end_sec) * SAMPLE_RATE)
        )
        return (
            max(
                0,
                min(end, self.source.num_samples) - min(start, self.source.num_samples),
            )
            / SAMPLE_RATE
        )

    def segment_duration_seconds(self, timeline: Timeline | None = None) -> float:
        tl = timeline or Timeline()
        tail = (
            float(self.fx_tail_sec)
            if (self.fx is not None and self.fx_tail_sec > 0.0)
            else 0.0
        )
        if self.length_beats is not None:
            return (
                tl.beats_to_seconds(float(self.start_beat) + float(self.length_beats))
                - tl.beats_to_seconds(float(self.start_beat))
                + tail
            )
        if self._is_beat_warped:
            tl = timeline or Timeline()
            markers = self._resolved_beat_warp_markers()
            end_beat_rel = float(markers[-1][1])
            return (
                tl.beats_to_seconds(float(self.start_beat) + end_beat_rel)
                - tl.beats_to_seconds(float(self.start_beat))
                + tail
            )
        if self.warp_markers:
            sec_markers = self._resolve_warp_markers_seconds(tl)
            assert sec_markers is not None
            return float(sec_markers[-1][1]) + tail
        if self.tempo_sync:
            src_bpm = self._effective_source_bpm()
            if src_bpm is not None:
                natural_beats = self._trimmed_seconds * (src_bpm / 60.0)
                return (
                    tl.beats_to_seconds(float(self.start_beat) + natural_beats)
                    - tl.beats_to_seconds(float(self.start_beat))
                    + tail
                )
        return self._trimmed_seconds / float(self.stretch_rate) + tail

    @property
    def end_beat(self) -> float:
        return self.end_beat_for(Timeline())

    def end_beat_for(self, timeline: Timeline) -> float:
        if self.length_beats is not None:
            return float(self.start_beat) + float(self.length_beats)
        if self._is_beat_warped:
            markers = self._resolved_beat_warp_markers()
            return float(self.start_beat) + float(markers[-1][1])
        if self.warp_markers and self.warp_units == "beats":
            return float(self.start_beat) + float(self.warp_markers[-1][1])
        if self.tempo_sync:
            src_bpm = self._effective_source_bpm()
            if src_bpm is not None:
                return float(self.start_beat) + self._trimmed_seconds * (src_bpm / 60.0)
        start_sec = timeline.beats_to_seconds(float(self.start_beat))
        return _seconds_to_beats(
            timeline, start_sec + self.segment_duration_seconds(timeline)
        )

    def render_segment(
        self,
        timeline: Timeline | None = None,
        *,
        groove_pool: Mapping[str, GrooveTemplate] | None = None,
        override_groove: str | GrooveTemplate | None = None,
        override_groove_timing: float | None = None,
        override_groove_velocity: float | None = None,
    ) -> AudioBuffer:
        """Render this clip's audio (trim/reverse/polarity/elastic-warp/groove/loop/pitch/gain/pan/fades), pre-placement."""
        assert isinstance(self.source, AudioBuffer)
        tl = timeline or Timeline()
        start = round(float(self.trim_start_sec) * SAMPLE_RATE)
        end = (
            self.source.num_samples
            if self.trim_end_sec is None
            else round(float(self.trim_end_sec) * SAMPLE_RATE)
        )
        start = max(0, min(start, self.source.num_samples))
        end = max(start, min(end, self.source.num_samples))
        seg = AudioBuffer(self.source.data[:, start:end].copy())
        if self.reverse:
            seg = seg.reverse()
        if self.phase_invert and seg.num_samples > 0:
            seg = AudioBuffer((-seg.data).astype(np.float32, copy=False))

        _tempo_loop_handled = False
        loop_cycle_samples: int | None = None
        if (
            self.loop
            and self.length_beats is not None
            and (self._is_beat_warped or self.tempo_sync)
            and bool(tl.tempo_points)
            and seg.num_samples > 0
        ):
            clip_start_b = float(self.start_beat)
            clip_start_samp = tl.beats_to_samples(clip_start_b)
            target_samples = (
                tl.beats_to_samples(clip_start_b + float(self.length_beats))
                - clip_start_samp
            )
            chunks: list[np.ndarray] = []
            if self._is_beat_warped:
                bw_markers = self._resolved_beat_warp_markers()
                loop_beats = float(bw_markers[-1][1])
                if loop_beats > 1e-9:
                    iter_offset = 0.0
                    while iter_offset < float(self.length_beats) - 1e-9:
                        warped_iter = _apply_beat_warp(
                            seg,
                            bw_markers,
                            start_beat=clip_start_b + iter_offset,
                            timeline=tl,
                            warp_mode=self.warp_mode,
                        )
                        if warped_iter.num_samples > 0:
                            chunks.append(warped_iter.data)
                        iter_offset += loop_beats
                    _tempo_loop_handled = True
            elif self.tempo_sync:
                src_bpm = self._effective_source_bpm()
                if src_bpm is None:
                    raise ParameterValidationError(
                        "AudioClip with tempo_sync=True requires source_bpm "
                        "(or a BPM-tagged bundled sample or length_beats)"
                    )
                trimmed_sec = seg.num_samples / float(SAMPLE_RATE)
                natural_beats = trimmed_sec * (src_bpm / 60.0)
                if self.loop_start_beats is not None or self.loop_end_beats is not None:
                    lb0 = (
                        0.0
                        if self.loop_start_beats is None
                        else float(self.loop_start_beats)
                    )
                    lb1 = (
                        natural_beats
                        if self.loop_end_beats is None
                        else float(self.loop_end_beats)
                    )
                    ls0 = round(lb0 * (60.0 / src_bpm) * SAMPLE_RATE)
                    ls1 = round(lb1 * (60.0 / src_bpm) * SAMPLE_RATE)
                    if ls1 == seg.num_samples + 1:
                        ls1 = seg.num_samples
                    if (
                        ls0 < 0
                        or ls0 >= seg.num_samples
                        or ls1 <= ls0
                        or ls1 > seg.num_samples
                    ):
                        raise ParameterValidationError(
                            f"AudioClip loop bounds [{self.loop_start_beats}, "
                            f"{self.loop_end_beats}] beats (samples [{ls0}, {ls1})) "
                            f"are out of range for segment of {seg.num_samples} samples"
                        )
                    loop_src = AudioBuffer._from_trusted(seg.data[:, ls0:ls1].copy())
                    loop_beats = lb1 - lb0
                else:
                    loop_src = seg
                    loop_beats = natural_beats
                if loop_beats > 1e-9 and loop_src.num_samples > 0:
                    iter_offset = 0.0
                    while iter_offset < float(self.length_beats) - 1e-9:
                        iter_beats = min(
                            loop_beats, float(self.length_beats) - iter_offset
                        )
                        iter_start_b = clip_start_b + iter_offset
                        if iter_beats < loop_beats - 1e-9:
                            part_samps = max(
                                1,
                                min(
                                    loop_src.num_samples,
                                    round(
                                        loop_src.num_samples * (iter_beats / loop_beats)
                                    ),
                                ),
                            )
                            iter_src = AudioBuffer._from_trusted(
                                loop_src.data[:, :part_samps].copy()
                            )
                        else:
                            iter_src = loop_src
                        iter_src_sec = iter_src.num_samples / float(SAMPLE_RATE)
                        iter_markers = build_tempo_sync_markers(
                            iter_src_sec, src_bpm, iter_start_b, tl
                        )
                        iter_target = max(
                            0,
                            tl.beats_to_samples(iter_start_b + iter_beats)
                            - tl.beats_to_samples(iter_start_b),
                        )
                        if iter_target > 0:
                            if len(iter_markers) == 2:
                                rate = iter_src.num_samples / float(iter_target)
                                warped_iter = time_stretch_buffer(
                                    iter_src,
                                    rate=rate,
                                    mode=self.warp_mode,
                                    target_samples=iter_target,
                                )
                            else:
                                warped_iter = _apply_warp(
                                    iter_src, iter_markers, mode=self.warp_mode
                                ).pad_or_trim(iter_target)
                            chunks.append(warped_iter.data)
                        iter_offset += loop_beats
                    _tempo_loop_handled = True

            if _tempo_loop_handled:
                if chunks:
                    loop_cycle_samples = int(chunks[0].shape[1])
                    assembled = np.concatenate(chunks, axis=1).astype(
                        np.float32, copy=False
                    )
                    xfade = round(
                        max(0.0, float(self.loop_crossfade_ms)) * SAMPLE_RATE / 1000.0
                    )
                    if xfade > 0 and len(chunks) > 1:
                        pos = 0
                        for ch_idx in range(len(chunks) - 1):
                            pos += int(chunks[ch_idx].shape[1])
                            half = min(
                                xfade // 2,
                                int(chunks[ch_idx].shape[1]) // 2,
                                int(chunks[ch_idx + 1].shape[1]) // 2,
                            )
                            if (
                                half > 0
                                and pos - half >= 0
                                and pos + half <= assembled.shape[1]
                            ):
                                ramp = np.linspace(1.0, 0.0, half, dtype=np.float32)
                                assembled[:, pos - half : pos] *= ramp
                                assembled[:, pos : pos + half] *= 1.0 - ramp
                    seg = AudioBuffer._from_trusted(assembled).pad_or_trim(
                        max(0, target_samples)
                    )
                else:
                    seg = AudioBuffer.silence(max(0, target_samples))

        if _tempo_loop_handled:
            pass
        elif self._is_beat_warped:
            markers = self._resolved_beat_warp_markers()
            if markers[-1][1] > 0.0 and seg.num_samples > 0:
                seg = _apply_beat_warp(
                    seg,
                    markers,
                    start_beat=float(self.start_beat),
                    timeline=tl,
                    warp_mode=self.warp_mode,
                )
        elif self.warp_markers:
            sec_markers = self._resolve_warp_markers_seconds(tl)
            assert sec_markers is not None
            seg = _apply_warp(seg, sec_markers, mode=self.warp_mode)
        elif self.tempo_sync:
            src_bpm = self._effective_source_bpm()
            if src_bpm is None:
                raise ParameterValidationError(
                    "AudioClip with tempo_sync=True requires source_bpm "
                    "(or a BPM-tagged bundled sample or length_beats)"
                )
            trimmed_sec = seg.num_samples / float(SAMPLE_RATE)
            if trimmed_sec > 0.0:
                markers = build_tempo_sync_markers(
                    trimmed_sec, src_bpm, float(self.start_beat), tl
                )
                if len(markers) == 2:
                    natural_beats = trimmed_sec * (src_bpm / 60.0)
                    target_samples = tl.beats_to_samples(
                        float(self.start_beat) + natural_beats
                    ) - tl.beats_to_samples(float(self.start_beat))
                    rate = (
                        seg.num_samples / float(target_samples)
                        if target_samples > 0
                        else 1.0
                    )
                    seg = time_stretch_buffer(
                        seg,
                        rate=rate,
                        mode=self.warp_mode,
                        target_samples=max(0, target_samples),
                    )
                else:
                    seg = _apply_warp(seg, markers, mode=self.warp_mode)
        elif abs(float(self.stretch_rate) - 1.0) > 1e-9:
            seg = time_stretch_buffer(
                seg, rate=float(self.stretch_rate), mode=self.warp_mode
            )

        if (
            abs(float(self.transpose_semitones)) > 1e-4
            or abs(float(self.detune_cents)) > 1e-4
            or self.formant_shift is not None
        ):
            seg = pitch_shift_buffer(
                seg,
                float(self.transpose_semitones),
                detune_cents=float(self.detune_cents),
                formant_shift=self.formant_shift,
                warp_mode=self.warp_mode,
            )

        if self.length_beats is not None and not _tempo_loop_handled:
            clip_start_samp = tl.beats_to_samples(float(self.start_beat))
            target_samples = (
                tl.beats_to_samples(float(self.start_beat) + float(self.length_beats))
                - clip_start_samp
            )
            if self.loop:
                if self.loop_start_beats is not None or self.loop_end_beats is not None:
                    loop_s0 = (
                        0
                        if self.loop_start_beats is None
                        else tl.beats_to_samples(
                            float(self.start_beat) + float(self.loop_start_beats)
                        )
                        - clip_start_samp
                    )
                    loop_s1 = (
                        seg.num_samples
                        if self.loop_end_beats is None
                        else tl.beats_to_samples(
                            float(self.start_beat) + float(self.loop_end_beats)
                        )
                        - clip_start_samp
                    )
                    if loop_s1 == seg.num_samples + 1:
                        loop_s1 = seg.num_samples
                    if (
                        loop_s0 < 0
                        or loop_s0 >= seg.num_samples
                        or loop_s1 <= loop_s0
                        or loop_s1 > seg.num_samples
                    ):
                        raise ParameterValidationError(
                            f"AudioClip loop bounds [{self.loop_start_beats}, "
                            f"{self.loop_end_beats}] beats (samples [{loop_s0}, {loop_s1})) "
                            f"are out of range for segment of {seg.num_samples} samples"
                        )
                    loop_region = AudioBuffer._from_trusted(
                        seg.data[:, loop_s0:loop_s1].copy()
                    )
                    post_handle = (
                        seg.data[:, loop_s1:] if loop_s1 < seg.num_samples else None
                    )
                    loop_cycle_samples = loop_region.num_samples
                    seg = _tile_loop_region(
                        loop_region,
                        target_samples,
                        float(self.loop_crossfade_ms),
                        post_handle=post_handle,
                    )
                elif target_samples > seg.num_samples:
                    loop_cycle_samples = seg.num_samples
                    seg = _tile_loop_region(
                        seg, target_samples, float(self.loop_crossfade_ms)
                    )
                else:
                    seg = seg.pad_or_trim(target_samples)
            else:
                seg = seg.pad_or_trim(target_samples)
        if self.pitch_map is not None and seg.num_samples > 0:
            seg = self.pitch_map.render(seg)
        if abs(float(self.pitch_semitones)) > 1e-9 and seg.num_samples > 0:
            from pedalboard import PitchShift

            shifted = PitchShift(semitones=float(self.pitch_semitones))(
                seg.data, SAMPLE_RATE
            )
            seg = AudioBuffer(shifted).pad_or_trim(seg.num_samples)
        clip_tl: Timeline | None = None
        if self.pitch_envelope is not None and seg.num_samples > 0:
            clip_tl = Timeline(bpm=tl.bpm, beats_per_bar=tl.beats_per_bar)
            pitch_curve = _eval_clip_envelope(
                self.pitch_envelope,
                clip_tl,
                seg.num_samples,
                loop_cycle_samples,
                loop_crossfade_ms=float(self.loop_crossfade_ms),
            )
            seg = pitch_shift_buffer_curve(
                seg,
                pitch_curve,
                warp_mode=self.warp_mode,
                formant_shift=self.formant_shift,
            )
        if abs(float(self.gain_db)) > 1e-12:
            seg = seg.apply_gain_db(float(self.gain_db))
        if abs(float(self.pan)) > 1e-12:
            seg = seg.apply_pan(float(self.pan))
        eff_groove_spec = self.groove if self.groove is not None else override_groove
        if eff_groove_spec is not None and seg.num_samples > 0:
            from vibewhl.core.errors import LookupValidationError
            from vibewhl.core.warp import quantize_audio_warp_markers
            from vibewhl.theory.groove import GROOVE_PRESETS

            if isinstance(eff_groove_spec, str):
                if groove_pool is not None and eff_groove_spec in groove_pool:
                    resolved_gtpl: GrooveTemplate = groove_pool[eff_groove_spec]
                elif eff_groove_spec in GROOVE_PRESETS:
                    resolved_gtpl = GROOVE_PRESETS[eff_groove_spec]
                else:
                    raise LookupValidationError(
                        f"Unknown groove {eff_groove_spec!r} on AudioClip; "
                        f"not found in Session Groove Pool or built-in presets."
                    )
            else:
                resolved_gtpl = eff_groove_spec
            eff_t_amt = (
                float(self.groove_timing_amount)
                if self.groove is not None or override_groove_timing is None
                else float(override_groove_timing)
            )
            eff_v_amt = (
                float(self.groove_velocity_amount)
                if self.groove is not None or override_groove_velocity is None
                else float(override_groove_velocity)
            )
            eff_q_amt = float(self.groove_quantize_amount)
            if eff_t_amt > 0.0 and eff_q_amt > 0.0:
                g_markers = quantize_audio_warp_markers(
                    seg,
                    grid=float(resolved_gtpl.grid_beats),
                    timeline=tl,
                    amount=eff_q_amt,
                    groove=resolved_gtpl,
                    timing_amount=eff_t_amt,
                    start_beat=float(self.start_beat),
                )
                if len(g_markers) > 2:
                    pre_len = seg.num_samples
                    seg = _apply_beat_warp(
                        seg,
                        [(m.source_sec, m.dest_beat) for m in g_markers],
                        start_beat=float(self.start_beat),
                        timeline=tl,
                        warp_mode=self.warp_mode,
                    ).pad_or_trim(pre_len)
            if eff_v_amt > 0.0 and seg.num_samples > 0:
                step_grid = max(1e-4, float(resolved_gtpl.grid_beats))
                step_cycle = max(1, int(resolved_gtpl.steps_per_cycle))
                n_samps = seg.num_samples
                sample_t = np.arange(n_samps, dtype=np.float64) / float(SAMPLE_RATE)
                start_b = float(self.start_beat)
                if not tl.tempo_points:
                    beats_arr = start_b + sample_t * (float(tl.bpm) / 60.0)
                else:
                    clip_start_sec = float(tl.beats_to_seconds(start_b))
                    dur_sec = float(n_samps) / float(SAMPLE_RATE)
                    clip_end_beat = max(
                        start_b + 1e-6,
                        float(_seconds_to_beats(tl, clip_start_sec + dur_sec)),
                    )
                    # Build a monotonic (sec -> beat) lookup grid including all tempo breakpoints
                    n_grid = max(16, int(np.ceil((clip_end_beat - start_b) * 8.0)) + 1)
                    base_beats = np.linspace(start_b, clip_end_beat, n_grid)
                    tp_beats = [
                        float(b)
                        for b, _ in tl.tempo_points
                        if start_b <= float(b) <= clip_end_beat
                    ]
                    if tp_beats:
                        grid_beats = np.unique(
                            np.concatenate(
                                [base_beats, np.asarray(tp_beats, dtype=np.float64)]
                            )
                        )
                    else:
                        grid_beats = base_beats
                    grid_secs = np.array(
                        [float(tl.beats_to_seconds(float(b))) for b in grid_beats],
                        dtype=np.float64,
                    )
                    beats_arr = np.interp(
                        clip_start_sec + sample_t, grid_secs, grid_beats
                    )
                step_idx_arr = (
                    np.floor(beats_arr / step_grid).astype(np.int64) % step_cycle
                )
                if (
                    resolved_gtpl.velocity_scales is not None
                    and len(resolved_gtpl.velocity_scales) > 0
                ):
                    v_tbl = np.asarray(resolved_gtpl.velocity_scales, dtype=np.float64)
                    raw_acc = v_tbl[step_idx_arr % len(v_tbl)]
                else:
                    bpb = max(1, int(tl.beats_per_bar))
                    bar_pos = np.mod(beats_arr, float(bpb))
                    raw_acc = np.ones(n_samps, dtype=np.float64)
                    raw_acc[bar_pos < step_grid] = float(resolved_gtpl.downbeat_accent)
                    if bpb >= 4:
                        bb_mask = (np.abs(bar_pos - 1.0) < step_grid) | (
                            np.abs(bar_pos - 3.0) < step_grid
                        )
                        raw_acc[bb_mask] = float(resolved_gtpl.backbeat_accent)
                    off_mask = (step_idx_arr % 2) == 1
                    raw_acc[off_mask] = float(resolved_gtpl.offbeat_soften)
                gain_env = np.clip(1.0 + (raw_acc - 1.0) * eff_v_amt, 0.25, 2.0)
                # Smooth step transitions (~6 ms Hann FIR) to eliminate rectangular click artifacts
                smooth_len = round(0.006 * SAMPLE_RATE)
                if smooth_len % 2 == 0:
                    smooth_len += 1
                if smooth_len >= 3 and n_samps >= 3:
                    win = np.hanning(smooth_len + 2)[1:-1]
                    win_sum = float(np.sum(win))
                    if win_sum > 0.0:
                        win = win / win_sum
                        pad = smooth_len // 2
                        padded = np.pad(gain_env, (pad, pad), mode="edge")
                        gain_env = np.convolve(padded, win, mode="valid")[:n_samps]
                # Headroom guard: prevent unbounded positive groove boosts from clipping hot audio
                peak_pre = float(np.max(np.abs(seg.data)))
                max_gain = float(np.max(gain_env))
                ceiling = max(1.0, peak_pre)
                if peak_pre > 0.0 and peak_pre * max_gain > ceiling:
                    gain_env = gain_env * (ceiling / (peak_pre * max_gain))
                gain_env_f32 = gain_env.astype(np.float32)
                seg = AudioBuffer._from_trusted(
                    (seg.data * gain_env_f32[np.newaxis, :]).astype(
                        np.float32, copy=False
                    )
                )
        if seg.num_samples > 0 and (
            self.gain_envelope is not None or self.pan_envelope is not None
        ):
            if clip_tl is None:
                clip_tl = Timeline(bpm=tl.bpm, beats_per_bar=tl.beats_per_bar)
            if self.gain_envelope is not None:
                gain_curve = _eval_clip_envelope(
                    self.gain_envelope,
                    clip_tl,
                    seg.num_samples,
                    loop_cycle_samples,
                    loop_crossfade_ms=float(self.loop_crossfade_ms),
                )
                seg = apply_gain_db_curve(seg, gain_curve)
            if self.pan_envelope is not None:
                pan_curve = _eval_clip_envelope(
                    self.pan_envelope,
                    clip_tl,
                    seg.num_samples,
                    loop_cycle_samples,
                    loop_crossfade_ms=float(self.loop_crossfade_ms),
                )
                seg = apply_pan_curve(seg, pan_curve)
        if self.fx is not None and seg.num_samples > 0:
            pre_tail_samples = seg.num_samples
            if self.fx_tail_sec > 0.0:
                tail_samps = round(float(self.fx_tail_sec) * SAMPLE_RATE)
                if tail_samps > 0:
                    seg = seg.pad_or_trim(seg.num_samples + tail_samps)
            compiled_fx_curves: dict[int | str, dict[str, np.ndarray]] | None = None
            if self.fx_envelopes:
                if clip_tl is None:
                    clip_tl = Timeline(bpm=tl.bpm, beats_per_bar=tl.beats_per_bar)
                compiled_fx_curves = {}
                pad_n = max(0, seg.num_samples - pre_tail_samples)
                for stage_key, pmap in self.fx_envelopes.items():
                    stage_out: dict[str, np.ndarray] = {}
                    for param_name, lane in pmap.items():
                        arr = _eval_clip_envelope(
                            lane,
                            clip_tl,
                            pre_tail_samples,
                            loop_cycle_samples,
                            loop_crossfade_ms=float(self.loop_crossfade_ms),
                        )
                        if pad_n > 0 and arr.size > 0:
                            arr = np.pad(arr, (0, pad_n), mode="edge")
                        stage_out[param_name] = arr
                    if stage_out:
                        compiled_fx_curves[stage_key] = stage_out
            proc = getattr(self.fx, "process", None)
            if callable(proc):
                fx_kwargs: dict[str, Any] = {}
                if compiled_fx_curves is not None:
                    try:
                        sig = inspect.signature(proc)
                        params = sig.parameters
                        has_varkw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD
                            for p in params.values()
                        )
                        if has_varkw or "param_curves" in params:
                            fx_kwargs["param_curves"] = compiled_fx_curves
                        if has_varkw or "timeline" in params:
                            fx_kwargs["timeline"] = clip_tl
                    except (TypeError, ValueError):
                        pass
                seg = proc(seg, **fx_kwargs) if fx_kwargs else proc(seg)
            elif callable(self.fx):
                seg = self.fx(seg)
        return _apply_declick_fades(seg, self)

    def _trimmed_data_view(self) -> np.ndarray:
        """Return a zero-copy ``(2, M)`` slice of ``self.source.data`` for ``[trim_start_sec, trim_end_sec)``."""
        assert isinstance(self.source, AudioBuffer)
        n = self.source.num_samples
        s0 = min(n, max(0, round(float(self.trim_start_sec) * SAMPLE_RATE)))
        s1 = (
            n
            if self.trim_end_sec is None
            else min(n, max(s0, round(float(self.trim_end_sec) * SAMPLE_RATE)))
        )
        return self.source.data[:, s0:s1]

    def extract_chords(
        self,
        *,
        timeline: Timeline | None = None,
        beat_resolution: float = 1.0,
        vocabulary: Literal["common", "extended"] = "common",
        transition_penalty: float = 0.25,
        min_energy_db: float = -45.0,
        detect_slash_bass: bool = True,
    ) -> ChordLane:
        """Non-destructively extract a :class:`ChordLane` from this clip's audio, aligned to ``start_beat``."""
        tl = timeline or Timeline()
        seg = self.render_segment(tl)
        lane = ChordLane.from_audio(
            seg,
            timeline=Timeline(bpm=tl.bpm, beats_per_bar=tl.beats_per_bar),
            beat_resolution=beat_resolution,
            vocabulary=vocabulary,
            transition_penalty=transition_penalty,
            min_energy_db=min_energy_db,
            detect_slash_bass=detect_slash_bass,
        )
        if abs(float(self.start_beat)) <= 1e-12 or not lane.blocks:
            return lane
        shifted = [
            ChordBlock(
                start_beat=b.start_beat + float(self.start_beat),
                duration_beats=b.duration_beats,
                chord=b.chord,
            )
            for b in lane.blocks
        ]
        return ChordLane(blocks=shifted)

    def slip(
        self,
        offset_sec: float | None = None,
        *,
        offset_beats: float | None = None,
        timeline: Timeline | None = None,
        bpm: float | None = None,
        clamp: bool = False,
    ) -> AudioClip:
        """Return a new :class:`AudioClip` with its source window slipped inside fixed timeline bounds.

        Shifts ``trim_start_sec`` and ``trim_end_sec`` by ``offset_sec`` (or
        ``offset_beats`` converted via ``timeline`` / ``bpm``) without moving
        ``start_beat`` or changing ``length_beats``.
        """
        assert isinstance(self.source, AudioBuffer)
        if (offset_sec is None) == (offset_beats is None):
            raise ParameterValidationError(
                "AudioClip.slip() requires exactly one of offset_sec or offset_beats"
            )
        if offset_sec is not None:
            delta_sec = _validate_finite_float("offset_sec", offset_sec)
        else:
            assert offset_beats is not None
            delta_beats = _validate_finite_float("offset_beats", offset_beats)
            if timeline is not None:
                sb = float(self.start_beat)
                delta_sec = float(
                    timeline.beats_to_seconds(max(0.0, sb + delta_beats))
                    - timeline.beats_to_seconds(sb)
                )
                if sb + delta_beats < 0.0:
                    eff_bpm = float(timeline.bpm)
                    delta_sec = delta_beats * 60.0 / eff_bpm
            else:
                eff_bpm = (
                    _validate_finite_float("bpm", bpm, min_value=1e-6)
                    if bpm is not None
                    else float(self.source_bpm or 120.0)
                )
                delta_sec = delta_beats * 60.0 / eff_bpm

        src_dur = self.source.num_samples / float(SAMPLE_RATE)
        cur_start = float(self.trim_start_sec)
        cur_end = src_dur if self.trim_end_sec is None else float(self.trim_end_sec)
        win_sec = cur_end - cur_start
        if win_sec <= 0.0:
            raise ParameterValidationError(
                "AudioClip.slip() requires a positive trimmed source window"
            )

        new_start = cur_start + delta_sec
        new_end = cur_end + delta_sec
        if clamp:
            max_start = max(0.0, src_dur - win_sec)
            new_start = min(max(0.0, new_start), max_start)
            new_end = min(src_dur, new_start + win_sec)
        else:
            if new_start < -1e-9 or new_end > src_dur + 1e-9:
                raise ParameterValidationError(
                    f"AudioClip.slip({delta_sec:+.6f}s) shifts window to "
                    f"[{new_start:.6f}s, {new_end:.6f}s], outside source bounds "
                    f"[0.000000s, {src_dur:.6f}s]. Pass clamp=True to clamp."
                )
            new_start = max(0.0, new_start)
            new_end = min(src_dur, new_end)
            if new_end <= new_start:
                raise ParameterValidationError(
                    "AudioClip.slip() produced an empty source window"
                )

        out = dataclasses.replace(
            self,
            trim_start_sec=float(new_start),
            trim_end_sec=float(new_end),
        )
        out.source_path = self.source_path
        return out

    def normalize_gain(
        self,
        target_dbfs: float = -1.0,
        *,
        mode: Literal["peak", "lufs", "rms", "true_peak"] = "peak",
        target: float | None = None,
        max_true_peak_dbtp: float | None = None,
    ) -> AudioClip:
        """Return a new :class:`AudioClip` with non-destructive ``gain_db`` set to hit ``target``.

        Measures the trimmed source window ``[trim_start_sec, trim_end_sec)`` via a zero-copy
        array view and returns a new clip sharing the same underlying :class:`AudioBuffer`.
        Silent or zero-length clips are returned unchanged.
        """
        from vibewhl.core._loudness import compute_normalize_gain_db_array

        eff_target = _validate_finite_float(
            "target" if target is not None else "target_dbfs",
            target if target is not None else target_dbfs,
        )
        tp_cap = (
            _validate_finite_float("max_true_peak_dbtp", max_true_peak_dbtp)
            if max_true_peak_dbtp is not None
            else None
        )
        assert isinstance(self.source, AudioBuffer)
        view = self._trimmed_data_view()
        gain_db = compute_normalize_gain_db_array(
            view,
            eff_target,
            self.source.sample_rate,
            mode=mode,
            max_true_peak_dbtp=tp_cap,
        )
        if gain_db is None:
            out = dataclasses.replace(self)
        else:
            out = dataclasses.replace(self, gain_db=float(gain_db))
        out.source_path = self.source_path
        return out

    def analyze_pitch_map(
        self,
        *,
        fmin_hz: float = 65.0,
        fmax_hz: float = 1200.0,
        min_note_sec: float = 0.05,
        mode: Literal["monophonic", "polyphonic"] = "monophonic",
        max_polyphony: int = 6,
    ) -> Any:
        """Analyze this clip's audio into a non-destructive :class:`AudioPitchMap`."""
        from vibewhl.core.pitch_map import AudioPitchMap

        assert isinstance(self.source, AudioBuffer)
        return AudioPitchMap.analyze(
            self.source,
            fmin_hz=fmin_hz,
            fmax_hz=fmax_hz,
            min_note_sec=min_note_sec,
            mode=mode,
            max_polyphony=max_polyphony,
        )

    def quantize(
        self,
        *,
        grid: float | str = 0.25,
        bpm: float | None = None,
        timeline: Timeline | None = None,
        amount: float = 1.0,
        groove: Any | None = None,
        swing: float = 0.0,
        sensitivity: float = 0.5,
        min_gap_ms: float = 45.0,
        threshold_db: float = -34.0,
        warp_mode: str | None = None,
    ) -> AudioClip:
        """Return a new :class:`AudioClip` quantized via inspectable beat-anchored warp markers."""
        from vibewhl.core.warp import quantize_audio_warp_markers

        assert isinstance(self.source, AudioBuffer)
        eff_bpm = (
            float(bpm)
            if bpm is not None
            else (
                float(timeline.bpm)
                if timeline is not None
                else float(self.source_bpm or 120.0)
            )
        )
        markers = quantize_audio_warp_markers(
            self.source,
            grid=grid,
            bpm=eff_bpm,
            timeline=timeline,
            amount=amount,
            groove=groove,
            swing=swing,
            sensitivity=sensitivity,
            min_gap_ms=min_gap_ms,
            threshold_db=threshold_db,
            start_beat=float(self.start_beat),
        )
        from dataclasses import replace as _dc_replace

        return _dc_replace(
            self,
            beat_warp_markers=[(m.source_sec, m.dest_beat) for m in markers],
            warp_mode=warp_mode if warp_mode is not None else self.warp_mode,
        )

    def to_pattern(
        self,
        *,
        mode: str = "melody",
        timeline: Timeline | None = None,
        bpm: float | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> Pattern:
        """Transcribe this clip's rendered audio segment into a ``Pattern``."""
        from vibewhl.core.transcription import audio_to_midi

        seg = self.render_segment(timeline=timeline)
        return audio_to_midi(
            seg,
            mode=mode,  # type: ignore[arg-type]
            timeline=timeline,
            bpm=bpm,
            name=name,
            **kwargs,
        )

    def extract_groove(
        self,
        *,
        name: str = "extracted",
        timeline: Timeline | None = None,
        bpm: float | None = None,
        grid_beats: float = 0.25,
        beats_per_bar: int = 4,
    ) -> GrooveTemplate:
        """Extract a ``GrooveTemplate`` from this clip's rendered audio segment."""
        from vibewhl.core.transcription import extract_groove_from_audio

        seg = self.render_segment(timeline=timeline)
        return extract_groove_from_audio(
            seg,
            name=name,
            timeline=timeline,
            bpm=bpm,
            grid_beats=grid_beats,
            beats_per_bar=beats_per_bar,
        )


@dataclass
class AutomationClip(Clip):
    """A placed AutomationLane. Lane points are clip-relative beats (0..length_beats).

    ``target`` is ``"volume"``/``"gain"`` (aliases incl. ``"volume_db"``),
    ``"pan"``, or the owning Track's name (volume). Applied to the track
    stem during Session render, after the track's own volume automation.

    Non-destructive playback transforms:
    - ``loop`` / ``loop_start_beats`` / ``loop_end_beats``: cycle a sub-region
      of ``lane`` across the clip duration.
    - ``offset_beats``: source-lane start offset in beats.
    - ``rate``: playback speed multiplier (> 0; 2.0 plays twice as fast).
    - ``value_scale`` / ``value_offset``: affine value transform ``v * scale + offset``.
    """

    lane: AutomationLane
    target: str
    start_beat: float
    length_beats: float
    mute: bool = False
    loop: bool = False
    loop_start_beats: float = 0.0
    loop_end_beats: float | None = None
    offset_beats: float = 0.0
    rate: float = 1.0
    value_scale: float = 1.0
    value_offset: float = 0.0

    def __post_init__(self) -> None:
        from vibewhl.core.errors import ParameterValidationError, validate_finite_float

        self.start_beat = _validate_start("AutomationClip.start_beat", self.start_beat)
        if float(self.length_beats) <= 0:
            raise ParameterValidationError(
                f"AutomationClip.length_beats must be > 0, got {self.length_beats}",
                parameter="AutomationClip.length_beats",
                value=self.length_beats,
                valid_range="> 0",
            )
        self.loop = bool(self.loop)
        self.loop_start_beats = validate_finite_float(
            "AutomationClip.loop_start_beats", self.loop_start_beats, min_value=0.0
        )
        if self.loop_end_beats is not None:
            self.loop_end_beats = validate_finite_float(
                "AutomationClip.loop_end_beats", self.loop_end_beats, min_value=0.0
            )
            if self.loop_end_beats <= self.loop_start_beats:
                raise ParameterValidationError(
                    f"AutomationClip.loop_end_beats ({self.loop_end_beats}) must be > "
                    f"loop_start_beats ({self.loop_start_beats})",
                    parameter="AutomationClip.loop_end_beats",
                    value=self.loop_end_beats,
                )
        self.offset_beats = validate_finite_float(
            "AutomationClip.offset_beats", self.offset_beats, min_value=0.0
        )
        self.rate = validate_finite_float("AutomationClip.rate", self.rate)
        if self.rate <= 0.0:
            raise ParameterValidationError(
                f"AutomationClip.rate must be > 0, got {self.rate}",
                parameter="AutomationClip.rate",
                value=self.rate,
                valid_range="> 0",
            )
        self.value_scale = validate_finite_float(
            "AutomationClip.value_scale", self.value_scale
        )
        self.value_offset = validate_finite_float(
            "AutomationClip.value_offset", self.value_offset
        )

    @property
    def end_beat(self) -> float:
        return float(self.start_beat) + float(self.length_beats)

    def resolve_lane(
        self,
        timeline: Timeline | None = None,
        *,
        start_beat: float = 0.0,
        end_beat: float | None = None,
    ) -> AutomationLane:
        """Resolve this clip's non-destructive transforms over clip-relative ``[start_beat, end_beat]``.

        Returned points are rebased so ``start_beat`` maps to beat ``0.0`` and
        ``end_beat`` maps to ``end_beat - start_beat`` (matching ``AutomationLane.slice``).
        """
        from vibewhl.core.automation import AutomationPoint

        clip_lo = max(0.0, float(start_beat))
        clip_hi = (
            float(self.length_beats)
            if end_beat is None
            else min(float(self.length_beats), float(end_beat))
        )
        if clip_hi <= clip_lo or not self.lane.points:
            return AutomationLane(curve=self.lane.curve)

        base = self.lane
        if abs(self.value_scale - 1.0) > 1e-12:
            base = base.scale(self.value_scale)
        if abs(self.value_offset) > 1e-12:
            base = base.offset(self.value_offset)

        rate = float(self.rate)
        off = float(self.offset_beats)
        if not self.loop and off == 0.0 and abs(rate - 1.0) <= 1e-12:
            return base.slice(clip_lo, clip_hi, timeline)

        src_lo = off + clip_lo * rate
        src_hi = off + clip_hi * rate
        if not self.loop:
            sliced = base.slice(src_lo, src_hi, timeline)
            return sliced.stretch(1.0 / rate) if abs(rate - 1.0) > 1e-12 else sliced

        lp_start = float(self.loop_start_beats)
        if self.loop_end_beats is not None:
            lp_end = float(self.loop_end_beats)
        else:
            max_pt_beat = max(p.beat for p in base.points)
            lp_end = (
                max_pt_beat
                if max_pt_beat > lp_start
                else lp_start + float(self.length_beats) * rate
            )
        lp_len = lp_end - lp_start
        if lp_len <= 1e-12:
            sliced = base.slice(src_lo, src_hi, timeline)
            return sliced.stretch(1.0 / rate) if abs(rate - 1.0) > 1e-12 else sliced

        combined: list[AutomationPoint] = []

        def _append_seg(
            seg_src_lo: float, seg_src_hi: float, dest_offset: float
        ) -> None:
            if seg_src_hi <= seg_src_lo + 1e-12:
                return
            seg = base.slice(seg_src_lo, seg_src_hi, timeline)
            if abs(rate - 1.0) > 1e-12:
                seg = seg.stretch(1.0 / rate)
            for p in seg.points:
                pt = AutomationPoint(
                    beat=p.beat + dest_offset,
                    value=p.value,
                    curve=p.curve,
                    tension=p.tension,
                )
                if (
                    combined
                    and abs(combined[-1].beat - pt.beat) <= 1e-12
                    and abs(combined[-1].value - pt.value) <= 1e-12
                ):
                    combined[-1] = pt
                else:
                    combined.append(pt)

        cur = src_lo
        if cur < lp_start:
            pre_hi = min(src_hi, lp_start)
            _append_seg(cur, pre_hi, (cur - src_lo) / rate)
            cur = pre_hi

        while cur < src_hi - 1e-12:
            pos_in_loop = (cur - lp_start) % lp_len
            seg_len = min(src_hi - cur, lp_len - pos_in_loop)
            _append_seg(
                lp_start + pos_in_loop,
                lp_start + pos_in_loop + seg_len,
                (cur - src_lo) / rate,
            )
            cur += seg_len

        return AutomationLane(points=combined, curve=base.curve)


def _apply_declick_fades(seg: AudioBuffer, clip: AudioClip) -> AudioBuffer:
    if seg.num_samples == 0:
        return seg
    data = seg.data.copy()

    def _fade_len(ms: float) -> int:
        eff = float(ms)
        if eff <= 0 and clip.declick:
            eff = 1.0
        return min(seg.num_samples, round(eff * SAMPLE_RATE / 1000.0))

    fin = _fade_len(clip.fade_in_ms)
    if fin > 0:
        ramp = _fade_ramp(fin, clip.fade_curve)
        data[:, :fin] *= ramp[np.newaxis, :].astype(np.float32)
    fout = _fade_len(clip.fade_out_ms)
    if fout > 0:
        ramp = _fade_ramp(fout, clip.fade_curve)
        data[:, seg.num_samples - fout :] *= ramp[::-1][np.newaxis, :].astype(
            np.float32
        )
    return AudioBuffer(data)


def assemble_audio_clips(
    clips: Sequence[AudioClip],
    timeline: Timeline,
    total_samples: int,
    *,
    overlap_mode: OverlapMode = "crossfade",
    section_muted: Callable[[AudioClip], bool] | None = None,
    groove_pool: Mapping[str, GrooveTemplate] | None = None,
    default_groove: str | GrooveTemplate | None = None,
    default_groove_timing: float | None = None,
    default_groove_velocity: float | None = None,
) -> AudioBuffer:
    """Assemble active AudioClips onto a fixed-size stereo buffer.

    Active clips are sorted by ``start_beat``. When ``overlap_mode="crossfade"``
    (default), overlapping spans between consecutive clips receive equal-power
    fade-out and fade-in curves. Pass ``overlap_mode="sum"`` to sum raw samples.
    """
    _validate_overlap_mode(overlap_mode)
    if total_samples <= 0:
        return AudioBuffer.silence(0)

    active = [
        clip
        for clip in clips
        if not clip.mute and not (section_muted is not None and section_muted(clip))
    ]
    active.sort(key=lambda c: float(c.start_beat))

    acc = np.zeros((2, total_samples), dtype=np.float32)
    prev_end = 0
    for clip in active:
        start_sample = timeline.beats_to_samples(float(clip.start_beat))
        if start_sample >= total_samples:
            continue
        seg = clip.render_segment(
            timeline,
            groove_pool=groove_pool,
            override_groove=default_groove,
            override_groove_timing=default_groove_timing,
            override_groove_velocity=default_groove_velocity,
        )
        if seg.num_samples <= 0:
            continue
        src_start = max(0, -start_sample)
        dst_start = max(0, start_sample)
        count = min(seg.num_samples - src_start, total_samples - dst_start)
        if count <= 0:
            continue
        seg_data = seg.data[:, src_start : src_start + count]
        dst_end = dst_start + count

        if overlap_mode == "crossfade" and dst_start < prev_end:
            ov_end = min(prev_end, dst_end)
            ov_len = ov_end - dst_start
            if ov_len > 0:
                fade_out_ramp, fade_in_ramp = _crossfade_ramps(ov_len, "equal_power")
                acc[:, dst_start:ov_end] = (
                    acc[:, dst_start:ov_end] * fade_out_ramp[np.newaxis, :]
                    + seg_data[:, :ov_len] * fade_in_ramp[np.newaxis, :]
                )
            if dst_end > ov_end:
                acc[:, ov_end:dst_end] += seg_data[:, ov_len:]
        else:
            acc[:, dst_start:dst_end] += seg_data
        prev_end = max(prev_end, dst_end)

    return AudioBuffer(acc)


# --------------------------------------------------------------------- Sections


@dataclass
class Section:
    """A named musical range on the Playlist."""

    name: str
    start_beat: float
    length_beats: float
    mute: bool = False

    def __post_init__(self) -> None:
        self.start_beat = _validate_start("Section.start_beat", self.start_beat)
        if float(self.length_beats) <= 0:
            raise ParameterValidationError(
                f"Section.length_beats must be > 0, got {self.length_beats}"
            )

    @property
    def end_beat(self) -> float:
        return float(self.start_beat) + float(self.length_beats)


@dataclass
class SectionsLane:
    """Sorted lane of Sections (gaps allowed)."""

    sections: list[Section] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.sections = sorted(self.sections, key=lambda s: s.start_beat)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.sections)

    def __len__(self) -> int:
        return len(self.sections)

    def __contains__(self, name: object) -> bool:
        return any(s.name == name for s in self.sections)

    def get(self, name: str) -> Section:
        for s in self.sections:
            if s.name == name:
                return s
        available = ", ".join(s.name for s in self.sections) or "(none)"
        raise LookupValidationError(f"Unknown section '{name}'. Available: {available}")

    def add_section(
        self, name: str, start_beat: float, length_beats: float, *, mute: bool = False
    ) -> Section:
        if name in self:
            raise ParameterValidationError(f"Section '{name}' already exists")
        sec = Section(
            name=name,
            start_beat=float(start_beat),
            length_beats=float(length_beats),
            mute=mute,
        )
        self.sections.append(sec)
        self.sections.sort(key=lambda s: s.start_beat)
        return sec

    def duplicate_section(
        self, name: str, *, new_name: str | None = None, at_beat: float | None = None
    ) -> Section:
        """Copy section metadata (name uniquified) placed right after the original by default.

        Default placement is an *insert*: sections starting at/after the
        insertion point shift right by the copied length (bar-insert
        semantics). An explicit `at_beat` copies without shifting anything.
        """
        orig = self.get(name)
        base = new_name or f"{orig.name} copy"
        candidate, i = base, 2
        while candidate in self:
            candidate = f"{base} {i}"
            i += 1
        dest = float(orig.end_beat if at_beat is None else at_beat)
        if at_beat is None:
            for s in self.sections:
                if s.start_beat >= dest:
                    s.start_beat += orig.length_beats
        sec = Section(
            name=candidate,
            start_beat=dest,
            length_beats=orig.length_beats,
            mute=orig.mute,
        )
        self.sections.append(sec)
        self.sections.sort(key=lambda s: s.start_beat)
        return sec

    def mute_section(self, name: str, mute: bool = True) -> Section:
        sec = self.get(name)
        sec.mute = bool(mute)
        return sec

    def remove_section(self, name: str) -> Section:
        """Remove and return the named Section, raising KeyError if not found."""
        sec = self.get(name)
        self.sections.remove(sec)
        return sec

    def reorder_sections(self, order: list[str]) -> SectionsLane:
        """Reorder sections to `order` (every section once) and pack `start_beat` contiguously."""
        if set(order) != {s.name for s in self.sections} or len(order) != len(
            self.sections
        ):
            raise ParameterValidationError(
                f"reorder_sections order must list every section once; got {list(order)}, "
                f"sections are {[s.name for s in self.sections]}"
            )
        cursor = min((s.start_beat for s in self.sections), default=0.0)
        by_name = {s.name: s for s in self.sections}
        reordered = [by_name[n] for n in order]
        for sec in reordered:
            sec.start_beat = cursor
            cursor += sec.length_beats
        self.sections = reordered
        return self

    def slice_range(self, start_beat: float, end_beat: float) -> SectionsLane:
        """Sections intersecting ``[start_beat, end_beat)``, clipped and rebased to 0."""
        out: list[Section] = []
        for s in self.sections:
            lo = max(s.start_beat, float(start_beat))
            hi = min(s.end_beat, float(end_beat))
            if hi <= lo:
                continue
            out.append(
                Section(
                    name=s.name,
                    start_beat=lo - float(start_beat),
                    length_beats=hi - lo,
                    mute=s.mute,
                )
            )
        return SectionsLane(sections=out)

    def section_at(self, beat: float) -> Section | None:
        for s in self.sections:
            if s.start_beat <= beat < s.end_beat:
                return s
        return None

    def muted_intervals(
        self,
        start_beat: float | None = None,
        end_beat: float | None = None,
    ) -> list[tuple[float, float]]:
        """Sorted, merged ``[lo, hi)`` beat intervals covered by muted sections."""
        lo_bound = float("-inf") if start_beat is None else float(start_beat)
        hi_bound = float("inf") if end_beat is None else float(end_beat)
        if hi_bound <= lo_bound:
            return []
        raw: list[tuple[float, float]] = []
        for s in self.sections:
            if not s.mute:
                continue
            lo = max(float(s.start_beat), lo_bound)
            hi = min(float(s.end_beat), hi_bound)
            if hi > lo:
                raw.append((lo, hi))
        if not raw:
            return []
        raw.sort(key=lambda iv: (iv[0], iv[1]))
        merged: list[tuple[float, float]] = [raw[0]]
        for lo, hi in raw[1:]:
            prev_lo, prev_hi = merged[-1]
            if lo <= prev_hi + 1e-12:
                merged[-1] = (prev_lo, max(prev_hi, hi))
            else:
                merged.append((lo, hi))
        return merged

    def active_spans(
        self, start_beat: float, end_beat: float
    ) -> list[tuple[float, float]]:
        """Unmuted ``[lo, hi)`` sub-intervals of ``[start_beat, end_beat)``."""
        lo, hi = float(start_beat), float(end_beat)
        if hi <= lo:
            return []
        muted = self.muted_intervals(lo, hi)
        if not muted:
            return [(lo, hi)]
        spans: list[tuple[float, float]] = []
        cursor = lo
        for m_lo, m_hi in muted:
            if m_lo > cursor:
                spans.append((cursor, m_lo))
            cursor = max(cursor, m_hi)
        if cursor < hi:
            spans.append((cursor, hi))
        return spans

    def has_unmuted_overlap(self, start_beat: float, end_beat: float) -> bool:
        """Return True if ``[start_beat, end_beat)`` has any non-empty unmuted span."""
        return bool(self.active_spans(start_beat, end_beat))

    def is_muted_at(self, beat: float) -> bool:
        b = float(beat)
        return any(lo <= b < hi for lo, hi in self.muted_intervals())


SectionLane = SectionsLane


# --------------------------------------------------------------------- Chord Lane


@dataclass
class ChordBlock:
    """One `(start_beat, duration_beats, Chord)` block on the Chord Lane."""

    start_beat: float
    duration_beats: float
    chord: Chord | str

    def __post_init__(self) -> None:
        self.start_beat = _validate_start("ChordBlock.start_beat", self.start_beat)
        if float(self.duration_beats) <= 0:
            raise ParameterValidationError(
                f"ChordBlock.duration_beats must be > 0, got {self.duration_beats}"
            )
        if isinstance(self.chord, str):
            self.chord = Chord.parse(self.chord)

    @property
    def end_beat(self) -> float:
        return float(self.start_beat) + float(self.duration_beats)


@dataclass
class ChordLane:
    """Global harmonic timeline of non-overlapping-or-gapped chord blocks."""

    blocks: list[ChordBlock] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.blocks = sorted(self.blocks, key=lambda b: b.start_beat)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.blocks)

    def __len__(self) -> int:
        return len(self.blocks)

    def add_chord(
        self, start_beat: float, chord: Chord | str, duration_beats: float
    ) -> ChordBlock:
        block = ChordBlock(
            start_beat=float(start_beat),
            duration_beats=float(duration_beats),
            chord=chord,
        )
        self.blocks.append(block)
        self.blocks.sort(key=lambda b: b.start_beat)
        return block

    add_block = add_chord

    def remove_chord(self, chord: ChordBlock | float) -> ChordBlock:
        """Remove and return a ChordBlock by object, index (int), or beat position (float)."""
        if isinstance(chord, ChordBlock):
            for i, b in enumerate(self.blocks):
                if b is chord:
                    return self.blocks.pop(i)
            for i, b in enumerate(self.blocks):
                if b == chord:
                    return self.blocks.pop(i)
            raise ParameterValidationError("ChordBlock not found in ChordLane")
        if isinstance(chord, int) and not isinstance(chord, bool):
            return self.blocks.pop(chord)
        if isinstance(chord, float):
            for i, b in enumerate(self.blocks):
                if abs(b.start_beat - chord) <= 1e-9:
                    return self.blocks.pop(i)
            for i, b in enumerate(self.blocks):
                if b.start_beat <= chord < b.end_beat:
                    return self.blocks.pop(i)
            raise LookupValidationError(f"No chord block found at beat {chord}")
        raise TypeValidationError(
            f"remove_chord() expected ChordBlock, int index, or float beat, got {type(chord).__name__}"
        )

    remove_block = remove_chord

    def block_at(self, beat: float) -> ChordBlock | None:
        for b in self.blocks:
            if b.start_beat <= beat < b.end_beat:
                return b
        return None

    def chord_at(self, beat: float) -> Chord | None:
        block = self.block_at(beat)
        return None if block is None else block.chord  # type: ignore[return-value]

    @classmethod
    def from_harte_lab(
        cls,
        source: str | Path,
        *,
        bpm: float,
        offset_sec: float = 0.0,
    ) -> ChordLane:
        """Load a Harte-format `.lab` chord annotation file (e.g., IdolSongsJp or RWC-Pop) into a `ChordLane`.

        Accepts either a file path or raw multi-line `.lab` text (`start_sec end_sec chord_label`).
        No-chord (`N`) and unknown (`X`) segments are skipped automatically.
        """
        if bpm <= 0:
            raise ParameterValidationError(f"bpm must be > 0, got {bpm}")
        if isinstance(source, Path) or (
            isinstance(source, str) and "\n" not in source and Path(source).is_file()
        ):
            raw_text = Path(source).read_text(encoding="utf-8")
        else:
            raw_text = str(source)

        beats_per_sec = float(bpm) / 60.0
        lane = cls()
        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 3:
                continue
            t0, t1, label = float(parts[0]), float(parts[1]), parts[2]
            chord = Chord.from_harte(label)
            if chord is None:
                continue
            start_b = max(0.0, (t0 - offset_sec) * beats_per_sec)
            end_b = max(start_b, (t1 - offset_sec) * beats_per_sec)
            dur_b = end_b - start_b
            if dur_b > 1e-6:
                lane.add_chord(start_b, chord, dur_b)
        return lane

    @classmethod
    def from_audio(
        cls,
        source: AudioBuffer | np.ndarray | str | Path,
        *,
        timeline: Timeline | None = None,
        bpm: float | None = None,
        beat_resolution: float = 1.0,
        vocabulary: Literal["common", "extended"] = "common",
        transition_penalty: float = 0.25,
        min_energy_db: float = -45.0,
        detect_slash_bass: bool = True,
        max_duration_sec: float | None = None,
    ) -> ChordLane:
        """Extract a :class:`ChordLane` directly from audio chroma (lazy ``librosa``)."""
        from vibewhl.core.transcription import extract_chords_from_audio

        return extract_chords_from_audio(
            source,
            timeline=timeline,
            bpm=bpm,
            beat_resolution=beat_resolution,
            vocabulary=vocabulary,
            transition_penalty=transition_penalty,
            min_energy_db=min_energy_db,
            detect_slash_bass=detect_slash_bass,
            max_duration_sec=max_duration_sec,
        )

    @classmethod
    def from_pattern(
        cls,
        pattern: Pattern,
        *,
        beat_resolution: float = 1.0,
        track: str | None = None,
        qualities: Sequence[str] | None = None,
        min_notes: int = 2,
    ) -> ChordLane:
        """Non-destructively extract a :class:`ChordLane` from polyphonic MIDI notes in ``pattern``."""
        import math

        if not isinstance(pattern, Pattern):
            raise TypeValidationError(
                f"ChordLane.from_pattern() requires a Pattern, got {type(pattern).__name__}"
            )
        res_b = float(beat_resolution)
        if not math.isfinite(res_b) or res_b <= 0.0:
            raise ParameterValidationError(
                f"beat_resolution must be finite and > 0, got {beat_resolution!r}"
            )
        if track is not None:
            if track not in pattern.tracks:
                raise LookupValidationError(
                    f"Pattern has no track {track!r}; available: {sorted(pattern.tracks)}"
                )
            notes = pattern.tracks[track]
        else:
            notes = pattern.notes

        if not notes:
            return cls()

        total_beats = max(
            float(pattern.end_beat),
            max(n.start_beat + n.duration_beats for n in notes),
        )
        if total_beats <= 0.0:
            return cls()

        n_windows = max(1, math.ceil(total_beats / res_b))
        blocks: list[ChordBlock] = []
        for w_idx in range(n_windows):
            b0 = w_idx * res_b
            b1 = min(total_beats, (w_idx + 1) * res_b)
            if b1 <= b0 + 1e-9:
                continue
            pc_weights: dict[int, float] = {}
            lowest_midi: int | None = None
            for n in notes:
                ov = min(n.start_beat + n.duration_beats, b1) - max(n.start_beat, b0)
                if ov <= 1e-9:
                    continue
                pc = int(n.pitch) % 12
                pc_weights[pc] = pc_weights.get(pc, 0.0) + ov * (
                    max(1, int(n.velocity)) / 127.0
                )
                if lowest_midi is None or int(n.pitch) < lowest_midi:
                    lowest_midi = int(n.pitch)
            if len(pc_weights) < int(min_notes):
                continue
            bass_pc = (lowest_midi % 12) if lowest_midi is not None else None
            chord = Chord.identify(
                list(pc_weights.keys()),
                bass_pc=bass_pc,
                weights=pc_weights,
                qualities=qualities,
            )
            if chord is None:
                continue
            dur = b1 - b0
            if (
                blocks
                and abs(blocks[-1].end_beat - b0) <= 1e-6
                and isinstance(blocks[-1].chord, Chord)
                and blocks[-1].chord.root_pc == chord.root_pc
                and blocks[-1].chord.quality == chord.quality
                and blocks[-1].chord.bass_pc == chord.bass_pc
            ):
                blocks[-1] = ChordBlock(
                    start_beat=blocks[-1].start_beat,
                    duration_beats=blocks[-1].duration_beats + dur,
                    chord=blocks[-1].chord,
                )
            else:
                blocks.append(
                    ChordBlock(start_beat=b0, duration_beats=dur, chord=chord)
                )
        return cls(blocks=blocks)


def quantize_note_to_chord(note: NoteEvent, chord: Chord) -> NoteEvent:
    """Nearest chord tone to `note.pitch` (ties resolve down; octave preserved)."""
    pcs = set(chord.pitch_classes)
    if note.pitch % 12 in pcs:
        return note.model_copy(deep=True)
    best = min(
        (c for c in range(128) if c % 12 in pcs),
        key=lambda c: (abs(c - note.pitch), c),
    )
    return note.model_copy(deep=True, update={"pitch": int(best)})


def quantize_note_to_key(
    note: NoteEvent,
    key: Key,
    *,
    mode: KeyMode = "snap",
    reference_key: Key | None = None,
) -> NoteEvent:
    """Snap or diatonically remap ``note`` into ``key`` (nearest tie-down for snap)."""
    v_mode = _validate_key_mode(mode)
    pcs = set(key.pitch_classes)
    if v_mode == "transpose" and reference_key is not None and reference_key != key:
        ref_root = int(reference_key.pitch_classes[0])
        dst_root = int(key.pitch_classes[0])
        ref_intervals = tuple(
            (pc - ref_root) % 12 for pc in reference_key.pitch_classes
        )
        dst_intervals = tuple((pc - dst_root) % 12 for pc in key.pitch_classes)
        # Find nearest scale note in reference_key
        best_ref_pitch = 0
        best_ref_deg = 0
        best_dist = 999
        for cand in range(128):
            rel = (cand - ref_root) % 12
            if rel in ref_intervals:
                dist = abs(cand - note.pitch)
                if dist < best_dist:
                    best_dist = dist
                    best_ref_pitch = cand
                    best_ref_deg = ref_intervals.index(rel)
        chromatic_offset = note.pitch - best_ref_pitch
        tonic_shift = ((dst_root - ref_root + 6) % 12) - 6
        dst_deg = best_ref_deg % len(dst_intervals)
        target = (
            best_ref_pitch
            - ref_intervals[best_ref_deg]
            + tonic_shift
            + dst_intervals[dst_deg]
            + chromatic_offset
        )
        clamped = max(0, min(127, int(target)))
        return note.model_copy(deep=True, update={"pitch": clamped})

    if note.pitch % 12 in pcs:
        return note.model_copy(deep=True)
    best = min(
        (c for c in range(128) if c % 12 in pcs),
        key=lambda c: (abs(c - note.pitch), c),
    )
    return note.model_copy(deep=True, update={"pitch": int(best)})


# --------------------------------------------------------------------- Expansion / rendering helpers


def expand_pattern_clip(
    clip: PatternClip,
    chord_lane: ChordLane | None = None,
    *,
    follow_chords: bool = False,
    key_map: KeyMap | None = None,
    follow_key: bool = False,
    key_mode: KeyMode | None = None,
    track_name: str | None = None,
    meter_map: MeterMap | None = None,
    groove_pool: Mapping[str, GrooveTemplate] | None = None,
) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
    """Absolute-beat notes/CC/bends for a PatternClip (transpose/gain/chance/follow applied)."""
    if clip.mute:
        return [], [], []
    assert isinstance(clip.pattern, Pattern)
    eff_follow_key = bool(follow_key or clip.follow_key)
    eff_key_mode = _validate_key_mode(
        key_mode if key_mode is not None else clip.key_mode
    )
    ref_key: Key | None = None
    if eff_follow_key and key_map is not None:
        ref_key = key_map.key_at(float(clip.start_beat))
        if ref_key is None and key_map.markers:
            ref_key = key_map.markers[0].key
    length = clip.effective_length_beats
    resolved = clip.pattern.resolve_chance(seed=clip.seed)
    lane_key = clip.track_lane or track_name
    if resolved.tracks:
        raw_notes = (
            resolved.tracks.get(lane_key, [])
            if lane_key is not None
            else list(resolved.notes)
        )
    else:
        raw_notes = resolved.notes
    notes = slice_notes_to_window(
        raw_notes, float(clip.offset_beats), float(clip.offset_beats) + length
    )
    scale = float(10.0 ** (float(clip.gain_db) / 20.0))
    out: list[NoteEvent] = []
    for n in notes:
        new_pitch = n.pitch + int(clip.transpose)
        if not 0 <= new_pitch <= 127:
            raise ParameterValidationError(
                f"PatternClip transpose {clip.transpose:+d} pushes pitch {n.pitch} out of 0..127"
            )
        vel = int(np.clip(round(n.velocity * scale), 0, 127))
        note = n.model_copy(
            deep=True,
            update={
                "start_beat": n.start_beat + float(clip.start_beat),
                "pitch": new_pitch,
                "velocity": vel,
                "chance": 1.0,
                "velocity_range": 0,
            },
        )
        if eff_follow_key and key_map is not None:
            active_key = key_map.key_at(note.start_beat)
            if active_key is not None:
                note = quantize_note_to_key(
                    note,
                    active_key,
                    mode=eff_key_mode,
                    reference_key=ref_key,
                )
        if follow_chords and chord_lane is not None:
            chord = chord_lane.chord_at(note.start_beat)
            if chord is not None:
                note = quantize_note_to_chord(note, chord)
        out.append(note)
    lo, hi = float(clip.offset_beats), float(clip.offset_beats) + length
    cc = [
        e.model_copy(deep=True, update={"beat": e.beat - lo + float(clip.start_beat)})
        for e in resolved.cc_events
        if lo <= e.beat < hi or (clip.length_beats is None and lo <= e.beat <= hi)
    ]
    bends = [
        e.model_copy(deep=True, update={"beat": e.beat - lo + float(clip.start_beat)})
        for e in resolved.pitch_bends
        if lo <= e.beat < hi or (clip.length_beats is None and lo <= e.beat <= hi)
    ]
    out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
    if clip.midi_fx is not None:
        effective_seed = (
            clip.midi_fx.seed
            if clip.seed == 0
            else int(clip.midi_fx.seed) + int(clip.seed)
        )
        out, cc, bends = clip.midi_fx.process(
            out,
            cc,
            bends,
            seed=effective_seed,
            key_resolver=key_map.key_at if key_map is not None else None,
        )
    if clip.groove is not None and out:
        resolved_clip_groove: str | GrooveTemplate = (
            groove_pool[clip.groove]
            if isinstance(clip.groove, str)
            and groove_pool is not None
            and clip.groove in groove_pool
            else clip.groove
        )
        out = apply_groove(
            out,
            resolved_clip_groove,
            meter_map=meter_map,
            quantize=clip.groove_quantize,
            global_amount=clip.groove_amount,
            seed=clip.seed,
        )
        out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
    return out, cc, bends


def filter_events_for_muted_sections(
    notes: list[NoteEvent],
    cc_events: list[CCEvent],
    pitch_bends: list[PitchBendEvent],
    sections: SectionsLane,
) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
    """Filter/truncate expanded MIDI events against muted intervals in ``sections``.

    - Notes starting inside any muted interval ``[m_lo, m_hi)`` are dropped.
    - Notes starting before a muted interval and extending past ``m_lo`` are
      truncated cleanly at ``m_lo`` (non-mutating; expression curves cropped).
    - CC and pitch-bend events inside any muted interval are dropped.
    """
    muted = sections.muted_intervals()
    if not muted:
        return notes, cc_events, pitch_bends

    def _in_muted(beat: float) -> bool:
        return any(m_lo <= beat < m_hi for m_lo, m_hi in muted)

    out_notes: list[NoteEvent] = []
    for n in notes:
        ns = float(n.start_beat)
        if _in_muted(ns):
            continue
        ne = ns + float(n.duration_beats)
        trunc_end = ne
        for m_lo, _m_hi in muted:
            if ns < m_lo < trunc_end:
                trunc_end = m_lo
                break
        if trunc_end < ne:
            new_dur = trunc_end - ns
            if new_dur <= 1e-12:
                continue
            update: dict[str, Any] = {"duration_beats": new_dur}
            if n.expression is not None:
                from vibewhl.core.timeline import NoteExpression

                def _crop_curve(
                    points: list[tuple[float, float]], curve_end: float
                ) -> list[tuple[float, float]]:
                    if not points:
                        return []
                    ordered = sorted((float(x), float(y)) for x, y in points)
                    xs = np.asarray([x for x, _ in ordered])
                    ys = np.asarray([y for _, y in ordered])
                    inside = [(x, y) for x, y in ordered if 0.0 < x < curve_end]
                    start_pt = (0.0, float(np.interp(0.0, xs, ys)))
                    end_pt = (curve_end, float(np.interp(curve_end, xs, ys)))
                    return [start_pt, *inside, end_pt]

                update["expression"] = NoteExpression(
                    pitch=_crop_curve(n.expression.pitch, new_dur),
                    timbre=_crop_curve(n.expression.timbre, new_dur),
                    pressure=_crop_curve(n.expression.pressure, new_dur),
                )
            out_notes.append(n.model_copy(deep=True, update=update))
        else:
            out_notes.append(n)

    out_cc = [e for e in cc_events if not _in_muted(float(e.beat))]
    out_bends = [e for e in pitch_bends if not _in_muted(float(e.beat))]
    return out_notes, out_cc, out_bends


def expand_pattern_clip_aftertouch(
    clip: PatternClip,
) -> tuple[list[AftertouchEvent], list[PolyAftertouchEvent]]:
    """Expand a PatternClip's channel and polyphonic aftertouch events with offset/length/transpose."""
    if clip.mute:
        return [], []
    length = clip.effective_length_beats
    if length <= 0.0:
        return [], []
    pat = clip.pattern
    lo = float(clip.offset_beats)
    hi = lo + length
    start = float(clip.start_beat)
    transpose = int(clip.transpose)
    at_out = [
        e.model_copy(deep=True, update={"beat": float(e.beat) - lo + start})
        for e in pat.aftertouch_events
        if lo <= e.beat < hi or (clip.length_beats is None and lo <= e.beat <= hi)
    ]
    poly_out: list[PolyAftertouchEvent] = []
    for e in pat.polytouch_events:
        if not (
            lo <= e.beat < hi or (clip.length_beats is None and lo <= e.beat <= hi)
        ):
            continue
        new_pitch = int(e.note) + transpose
        if not 0 <= new_pitch <= 127:
            raise ParameterValidationError(
                f"PatternClip transpose {transpose:+d} pushes polytouch note {e.note} out of 0..127"
            )
        poly_out.append(
            e.model_copy(
                deep=True,
                update={"beat": float(e.beat) - lo + start, "note": new_pitch},
            )
        )
    at_out.sort(key=lambda e: e.beat)
    poly_out.sort(key=lambda e: (e.beat, e.note))
    return at_out, poly_out


def filter_aftertouch_for_muted_sections(
    aftertouch_events: Sequence[AftertouchEvent],
    polytouch_events: Sequence[PolyAftertouchEvent],
    sections: SectionsLane,
) -> tuple[list[AftertouchEvent], list[PolyAftertouchEvent]]:
    """Drop channel and polyphonic aftertouch events falling inside muted intervals."""
    muted = sections.muted_intervals()
    if not muted:
        return list(aftertouch_events), list(polytouch_events)

    def _in_muted(beat: float) -> bool:
        return any(m_lo <= beat < m_hi for m_lo, m_hi in muted)

    return (
        [e for e in aftertouch_events if not _in_muted(float(e.beat))],
        [e for e in polytouch_events if not _in_muted(float(e.beat))],
    )


def project_aftertouch_to_notes(
    notes: Sequence[NoteEvent],
    aftertouch_events: Sequence[AftertouchEvent] | None = None,
    polytouch_events: Sequence[PolyAftertouchEvent] | None = None,
) -> list[NoteEvent]:
    """Project channel/polyphonic aftertouch onto copied ``NoteEvent.expression.pressure`` (poly > channel)."""
    if not notes or (not aftertouch_events and not polytouch_events):
        return list(notes)

    ch_at: dict[int, list[tuple[float, float]]] = {}
    for ev in aftertouch_events or ():
        ch_at.setdefault(int(ev.channel), []).append(
            (float(ev.beat), float(ev.value) / 127.0)
        )
    for pts in ch_at.values():
        pts.sort(key=lambda p: p[0])

    ch_poly: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for pev in polytouch_events or ():
        ch_poly.setdefault((int(pev.channel), int(pev.note)), []).append(
            (float(pev.beat), float(pev.value) / 127.0)
        )
    for pts in ch_poly.values():
        pts.sort(key=lambda p: p[0])

    out: list[NoteEvent] = []
    for note in notes:
        if note.expression is not None and note.expression.pressure:
            out.append(note.model_copy(deep=True))
            continue
        ch = int(note.channel)
        pitch = int(note.pitch)
        ns = float(note.start_beat)
        dur = float(note.duration_beats)
        ne = ns + dur

        # Polyphonic aftertouch takes precedence over channel aftertouch when present in note span.
        poly_pts = ch_poly.get((ch, pitch))
        src_pts: list[tuple[float, float]] | None = None
        if poly_pts:
            in_poly = [p for p in poly_pts if ns <= p[0] <= ne]
            prior_poly = [p for p in poly_pts if p[0] < ns]
            if in_poly or prior_poly:
                src_pts = poly_pts
        if src_pts is None:
            at_pts = ch_at.get(ch)
            if at_pts:
                in_at = [p for p in at_pts if ns <= p[0] <= ne]
                prior_at = [p for p in at_pts if p[0] < ns]
                if in_at or prior_at:
                    src_pts = at_pts

        if src_pts is None:
            out.append(note.model_copy(deep=True))
            continue

        xs = np.asarray([p[0] for p in src_pts], dtype=np.float64)
        ys = np.asarray([p[1] for p in src_pts], dtype=np.float64)
        start_val = float(np.interp(ns, xs, ys)) if ns >= xs[0] else 0.0
        rel_pts: list[tuple[float, float]] = [(0.0, start_val)]
        for bx, by in src_pts:
            if ns < bx < ne:
                rel_pts.append((bx - ns, by))
        end_val = float(np.interp(ne, xs, ys)) if ne >= xs[0] else 0.0
        rel_pts.append((dur, end_val))

        if note.expression is not None:
            expr = NoteExpression(
                pitch=list(note.expression.pitch),
                timbre=list(note.expression.timbre),
                pressure=rel_pts,
            )
        else:
            expr = NoteExpression(pressure=rel_pts)
        out.append(note.model_copy(deep=True, update={"expression": expr}))
    return out


def mask_audio_for_muted_sections(
    seg: AudioBuffer,
    *,
    clip_start_beat: float,
    sections: SectionsLane,
    timeline: Timeline,
    ramp_ms: float = 2.0,
) -> AudioBuffer:
    """Zero samples of ``seg`` falling in muted section intervals with anti-click ramps.

    Samples inside muted intervals ``[s0, s1)`` are set strictly to ``0.0``.
    Short raised-cosine ramps are applied on the unmuted side immediately before
    ``s0`` (fade-out to 0) and immediately after ``s1`` (fade-in from 0).
    """
    n_samples = seg.num_samples
    if n_samples <= 0:
        return seg
    muted = sections.muted_intervals()
    if not muted:
        return seg

    clip_start_sample = timeline.beats_to_samples(float(clip_start_beat))
    raw_intervals: list[tuple[int, int]] = []
    for m_lo, m_hi in muted:
        s0 = max(0, timeline.beats_to_samples(m_lo) - clip_start_sample)
        s1 = min(n_samples, timeline.beats_to_samples(m_hi) - clip_start_sample)
        if s1 > s0:
            raw_intervals.append((s0, s1))
    if not raw_intervals:
        return seg

    raw_intervals.sort()
    merged: list[tuple[int, int]] = [raw_intervals[0]]
    for s0, s1 in raw_intervals[1:]:
        prev_s0, prev_s1 = merged[-1]
        if s0 <= prev_s1:
            merged[-1] = (prev_s0, max(prev_s1, s1))
        else:
            merged.append((s0, s1))

    ramp_samples = max(1, round(float(ramp_ms) * SAMPLE_RATE / 1000.0))
    mask = np.ones(n_samples, dtype=np.float32)
    for s0, s1 in merged:
        mask[s0:s1] = 0.0
        if s0 > 0:
            r_out = min(ramp_samples, s0)
            t_out = np.arange(1, r_out + 1, dtype=np.float64) / float(r_out)
            ramp_out = (0.5 + 0.5 * np.cos(np.pi * t_out)).astype(np.float32)
            mask[s0 - r_out : s0] = np.minimum(mask[s0 - r_out : s0], ramp_out)
        if s1 < n_samples:
            r_in = min(ramp_samples, n_samples - s1)
            t_in = np.arange(r_in, dtype=np.float64) / float(r_in)
            ramp_in = (0.5 - 0.5 * np.cos(np.pi * t_in)).astype(np.float32)
            mask[s1 : s1 + r_in] = np.minimum(mask[s1 : s1 + r_in], ramp_in)

    return AudioBuffer((seg.data * mask[np.newaxis, :]).astype(np.float32, copy=False))


def render_instrument_notes(
    instrument: Any,
    notes: list[NoteEvent],
    timeline: Timeline,
    total_beats: float,
    *,
    cc_events: list[CCEvent] | None = None,
    pitch_bends: list[PitchBendEvent] | None = None,
    aftertouch_events: Sequence[AftertouchEvent] | None = None,
    polytouch_events: Sequence[PolyAftertouchEvent] | None = None,
    param_automation: dict[str, Any] | None = None,
    strict_events: bool = False,
    tuning: TuningProtocol | Callable[[int], float] | None = None,
) -> AudioBuffer:
    """Call `instrument.render(...)` passing only the kwargs its signature accepts."""
    render = getattr(instrument, "render", None)
    if not callable(render):
        raise TypeValidationError(
            f"Instrument {type(instrument).__name__} has no callable render(notes, ...)"
        )
    params = inspect.signature(render).parameters
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if "timeline" in params or accepts_any:
        kwargs["timeline"] = timeline
    if "duration_beats" in params:
        kwargs["duration_beats"] = float(total_beats)
    elif "duration_seconds" in params or accepts_any:
        kwargs["duration_seconds"] = timeline.beats_to_seconds(float(total_beats))
    caps_fn = getattr(instrument, "render_capabilities", None)
    caps: Mapping[str, bool] = caps_fn() if callable(caps_fn) else {}
    omitted: list[str] = []
    if cc_events:
        if ("cc_events" in params or accepts_any) and caps.get("cc_events", True):
            kwargs["cc_events"] = list(cc_events)
        else:
            omitted.append("cc_events")
    if pitch_bends:
        if ("pitch_bends" in params or accepts_any) and caps.get("pitch_bends", True):
            kwargs["pitch_bends"] = list(pitch_bends)
        else:
            omitted.append("pitch_bends")
    eff_notes = notes
    unhandled_at: Sequence[AftertouchEvent] | None = None
    unhandled_poly: Sequence[PolyAftertouchEvent] | None = None
    if aftertouch_events:
        if ("aftertouch_events" in params or accepts_any) and caps.get(
            "aftertouch_events", True
        ):
            kwargs["aftertouch_events"] = list(aftertouch_events)
        else:
            unhandled_at = aftertouch_events
    if polytouch_events:
        if ("polytouch_events" in params or accepts_any) and caps.get(
            "polytouch_events", True
        ):
            kwargs["polytouch_events"] = list(polytouch_events)
        else:
            unhandled_poly = polytouch_events
    if unhandled_at or unhandled_poly:
        eff_notes = project_aftertouch_to_notes(
            eff_notes,
            aftertouch_events=unhandled_at,
            polytouch_events=unhandled_poly,
        )
    if param_automation:
        if ("param_automation" in params or accepts_any) and caps.get(
            "param_automation", True
        ):
            kwargs["param_automation"] = dict(param_automation)
        else:
            omitted.append("param_automation")
    if tuning is not None:
        if ("tuning" in params or accepts_any) and caps.get("tuning", True):
            kwargs["tuning"] = tuning
        else:
            inst_name = type(instrument).__name__
            msg_tuning = (
                f"{inst_name}.render() does not accept 'tuning'; "
                "rendering in default 12-TET instead."
            )
            if strict_events:
                raise ParameterValidationError(msg_tuning)
            warnings.warn(
                msg_tuning,
                UserWarning,
                stacklevel=2,
            )

    if omitted:
        inst_name = type(instrument).__name__
        joined = ", ".join(omitted)
        msg = (
            f"{inst_name}.render() does not accept {joined}; "
            f"dropping unsupported expressive event(s)."
        )
        if strict_events:
            raise ParameterValidationError(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)
    buf = render(eff_notes, **kwargs)
    if not isinstance(buf, AudioBuffer):
        raise TypeValidationError(
            f"Instrument.render returned {type(buf).__name__}, expected AudioBuffer"
        )
    return buf


def clip_summary(clip: Clip, timeline: Timeline | None = None) -> dict[str, Any]:
    """Read-only structured summary of one clip (for Session.inspect())."""
    base: dict[str, Any] = {
        "type": type(clip).__name__,
        "start_beat": float(clip.start_beat),
        "mute": bool(clip.mute),
    }
    if isinstance(clip, PatternClip):
        assert isinstance(clip.pattern, Pattern)
        base.update(
            {
                "end_beat": float(clip.end_beat),
                "length_beats": float(clip.effective_length_beats),
                "offset_beats": float(clip.offset_beats),
                "transpose": int(clip.transpose),
                "gain_db": float(clip.gain_db),
                "follow_chords": bool(clip.follow_chords),
                "pattern_name": clip.pattern.name,
                "num_notes": len(clip.pattern),
                "groove": clip.groove.name
                if isinstance(clip.groove, GrooveTemplate)
                else clip.groove,
                "groove_amount": float(clip.groove_amount),
                "groove_quantize": float(clip.groove_quantize),
                "midi_fx_stages": (
                    [st.name for st in clip.midi_fx.stages]
                    if clip.midi_fx is not None and hasattr(clip.midi_fx, "stages")
                    else (
                        [
                            f"{c.name}:{st.name}"
                            for c in clip.midi_fx.chains
                            for st in getattr(c.midi_fx, "stages", ())
                        ]
                        or [f"MidiFXRack({getattr(clip.midi_fx, 'name', 'rack')})"]
                        if clip.midi_fx is not None and hasattr(clip.midi_fx, "chains")
                        else []
                    )
                ),
                "midi_fx_stage_details": (
                    clip.midi_fx.inspect() if clip.midi_fx is not None else []
                ),
            }
        )
    elif isinstance(clip, AudioClip):
        base.update(
            {
                "end_beat": float(clip.end_beat_for(timeline or Timeline())),
                "trim_start_sec": float(clip.trim_start_sec),
                "trim_end_sec": clip.trim_end_sec,
                "gain_db": float(clip.gain_db),
                "pan": float(clip.pan),
                "fade_in_ms": float(clip.fade_in_ms),
                "fade_out_ms": float(clip.fade_out_ms),
                "fade_curve": clip.fade_curve,
                "declick": bool(clip.declick),
                "stretch_rate": float(clip.stretch_rate),
                "reverse": bool(clip.reverse),
                "loop": bool(clip.loop),
                "loop_start_beats": clip.loop_start_beats,
                "loop_end_beats": clip.loop_end_beats,
                "loop_crossfade_ms": float(clip.loop_crossfade_ms),
                "pitch_semitones": float(clip.pitch_semitones),
                "source_bpm": float(clip.source_bpm)
                if clip.source_bpm is not None
                else None,
                "tempo_sync": bool(clip.tempo_sync),
                "follow_tempo": bool(clip.follow_tempo),
                "warp_mode": str(clip.warp_mode),
                "warp_units": str(clip.warp_units),
                "num_warp_markers": len(clip.warp_markers) if clip.warp_markers else 0,
                "beat_warp_markers": (
                    [[float(a), float(b)] for a, b in clip.beat_warp_markers]
                    if clip.beat_warp_markers is not None
                    else None
                ),
                "transpose_semitones": float(clip.transpose_semitones),
                "detune_cents": float(clip.detune_cents),
                "formant_shift": float(clip.formant_shift)
                if clip.formant_shift is not None
                else None,
                "phase_invert": bool(clip.phase_invert),
                "groove": (
                    clip.groove.name
                    if isinstance(clip.groove, GrooveTemplate)
                    else clip.groove
                ),
                "groove_timing_amount": float(clip.groove_timing_amount),
                "groove_velocity_amount": float(clip.groove_velocity_amount),
                "groove_quantize_amount": float(clip.groove_quantize_amount),
            }
        )
    elif isinstance(clip, AutomationClip):
        base.update(
            {
                "end_beat": float(clip.end_beat),
                "length_beats": float(clip.length_beats),
                "target": clip.target,
            }
        )
    return base


def _copy_clip_shifted(clip: Clip, new_start: float) -> Clip:
    if isinstance(clip, (PatternClip, AudioClip, AutomationClip)):
        return dataclasses.replace(clip, start_beat=float(new_start))
    raise TypeValidationError(f"Unsupported Clip subclass: {type(clip).__name__}")


@dataclass(frozen=True)
class KeyMarker:
    """A timeline key/scale change taking effect at ``start_beat``."""

    start_beat: float
    tonic: str
    mode: str = "major"
    label: str = ""
    tuning: Any = None

    def __post_init__(self) -> None:
        if float(self.start_beat) < 0.0:
            raise ParameterValidationError(
                f"KeyMarker.start_beat must be >= 0, got {self.start_beat}"
            )
        # Validate tonic and mode eagerly
        _ = Key(self.tonic, self.mode, tuning=self.tuning)

    @property
    def key(self) -> Key:
        return Key(self.tonic, self.mode, tuning=self.tuning)


@dataclass
class KeyMap:
    """Sorted timeline map of key/mode changes (mid-song modulations)."""

    markers: list[KeyMarker] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.markers.sort(key=lambda m: float(m.start_beat))

    def __len__(self) -> int:
        return len(self.markers)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.markers)

    def add(
        self,
        start_beat: float,
        tonic: str,
        mode: str = "major",
        *,
        label: str = "",
        tuning: Any = None,
    ) -> KeyMarker:
        marker = KeyMarker(
            start_beat=float(start_beat),
            tonic=tonic,
            mode=mode,
            label=label,
            tuning=tuning,
        )
        self.markers = [
            m for m in self.markers if abs(m.start_beat - marker.start_beat) > 1e-9
        ]
        self.markers.append(marker)
        self.markers.sort(key=lambda m: float(m.start_beat))
        return marker

    def modulate_at(
        self,
        start_beat: float,
        semitones: int,
        *,
        mode: str | None = None,
        label: str = "",
    ) -> KeyMarker:
        """Insert a key marker modulated by ``semitones`` from the active key before ``start_beat``."""
        sb = float(start_beat)
        if sb < 0.0:
            raise ParameterValidationError(
                f"KeyMarker.start_beat must be >= 0, got {start_beat}"
            )
        if sb == 0.0 and any(abs(m.start_beat) <= 1e-9 for m in self.markers):
            raise ParameterValidationError(
                "Cannot call modulate_at(0.0, ...) when a marker already exists at beat 0.0; "
                "use add(0.0, ...) to replace the initial key."
            )
        prev = self.key_at(max(0.0, sb - 1e-6))
        if prev is None:
            raise ParameterValidationError(
                "Cannot call modulate_at() on an empty KeyMap; add an initial key first."
            )
        modulated = prev.modulate(semitones)
        new_key = (
            Key(modulated.tonic, mode, tuning=modulated.tuning)
            if mode is not None
            else modulated
        )
        return self.add(
            sb, new_key.tonic, new_key.mode, label=label, tuning=new_key.tuning
        )

    def key_at(self, beat: float) -> Key | None:
        """Return the active ``Key`` at ``beat`` (or None if no marker at/before ``beat``)."""
        active: KeyMarker | None = None
        for m in self.markers:
            if m.start_beat <= float(beat) + 1e-9:
                active = m
            else:
                break
        return active.key if active is not None else None


# --------------------------------------------------------------------- Playlist


def _resolve_add_clip_args(
    track_name: str | Clip | None,
    clip: Clip | str | None,
    track: str | None,
    *,
    method_name: str = "add_clip",
) -> tuple[str, Clip]:
    """Normalize `(track_name, clip)` and `(clip, track=...)` arguments for `add_clip`.

    Deprecates reversed positional `(clip, track_name)` and rejects conflicting
    or mistyped inputs with clear `TypeError` messages.
    """
    resolved_track: str | None = None
    resolved_clip: Clip | None = None

    if isinstance(track_name, Clip):
        resolved_clip = track_name
        if clip is not None and track is not None:
            raise TypeValidationError(
                f"{method_name}() received multiple values for track name "
                "(both positional and keyword 'track=')"
            )
        if track is not None:
            if not isinstance(track, str):
                raise TypeValidationError(
                    f"{method_name}() expected 'track' to be a str, got {type(track).__name__}"
                )
            resolved_track = track
        elif isinstance(clip, str):
            warnings.warn(
                f"Passing (clip, track_name) positionally to {method_name}() is deprecated; "
                f"use {method_name}(track_name, clip) or {method_name}(clip, track=...) instead.",
                VibewhlDeprecationWarning,
                stacklevel=3,
            )
            resolved_track = clip
        elif clip is None:
            raise TypeValidationError(
                f"{method_name}(clip, track=...) requires a track name via 'track=' "
                f"or {method_name}(track_name, clip)"
            )
        else:
            raise TypeValidationError(
                f"{method_name}() expected track name (str) or 'track=' keyword, "
                f"got {type(clip).__name__}"
            )
    elif track_name is None:
        if track is None:
            raise TypeValidationError(
                f"{method_name}() requires a track name via {method_name}(track_name, clip) "
                f"or {method_name}(clip, track=...)"
            )
        if not isinstance(track, str):
            raise TypeValidationError(
                f"{method_name}() expected 'track' to be a str, got {type(track).__name__}"
            )
        if not isinstance(clip, Clip):
            raise TypeValidationError(
                f"{method_name}() expected a Clip, got {type(clip).__name__}"
            )
        resolved_track = track
        resolved_clip = clip
    elif isinstance(track_name, str):
        if track is not None:
            raise TypeValidationError(
                f"{method_name}() received multiple values for track name "
                "(both positional 'track_name' and keyword 'track=')"
            )
        if not isinstance(clip, Clip):
            raise TypeValidationError(
                f"{method_name}() expected a Clip, got {type(clip).__name__}"
            )
        resolved_track = track_name
        resolved_clip = clip
    else:
        raise TypeValidationError(
            f"{method_name}() expected 'track_name' (str) or Clip as first argument, "
            f"got {type(track_name).__name__}"
        )

    return resolved_track, resolved_clip


def _trim_audio_clip_interval(
    clip: AudioClip,
    *,
    start_beat: float,
    src_lo: float,
    src_hi: float,
    **overrides: Any,
) -> AudioClip | None:
    """Return a non-destructively trimmed ``AudioClip`` for source interval ``[src_lo, src_hi]``."""
    assert isinstance(clip.source, AudioBuffer)
    src_dur = clip.source.duration_seconds
    base_trim = float(clip.trim_start_sec)
    trim_end0 = min(src_dur, base_trim + clip._trimmed_seconds)
    if clip.reverse:
        trim_start = max(0.0, trim_end0 - src_hi)
        trim_end = min(src_dur, trim_end0 - src_lo)
    else:
        trim_start = max(0.0, base_trim + src_lo)
        trim_end = min(src_dur, base_trim + src_hi)
    if trim_end <= trim_start:
        return None
    return dataclasses.replace(
        clip,
        start_beat=start_beat,
        trim_start_sec=trim_start,
        trim_end_sec=trim_end,
        **overrides,
    )


def _trim_audio_clip_insets(
    clip: AudioClip,
    *,
    start_beat: float,
    pre_src: float,
    post_src: float,
    **overrides: Any,
) -> AudioClip | None:
    """Return a non-destructively trimmed ``AudioClip`` inset by ``(pre_src, post_src)`` seconds."""
    assert isinstance(clip.source, AudioBuffer)
    src_dur = clip.source.duration_seconds
    base_trim = float(clip.trim_start_sec)
    trim_end0 = min(src_dur, base_trim + clip._trimmed_seconds)
    if clip.reverse:
        trim_start = max(0.0, base_trim + post_src)
        trim_end = min(src_dur, trim_end0 - pre_src)
    else:
        trim_start = max(0.0, base_trim + pre_src)
        trim_end = min(src_dur, trim_end0 - post_src)
    if trim_end <= trim_start:
        return None
    return dataclasses.replace(
        clip,
        start_beat=start_beat,
        trim_start_sec=trim_start,
        trim_end_sec=trim_end,
        **overrides,
    )


@dataclass
class Marker:
    """Standalone point marker on a Playlist arrangement timeline."""

    beat: float
    name: str
    color: str = ""
    comment: str = ""

    def __post_init__(self) -> None:
        self.beat = float(self.beat)
        if self.beat < 0.0:
            from vibewhl.core.errors import ParameterValidationError

            raise ParameterValidationError(f"Marker.beat must be >= 0, got {self.beat}")
        self.name = str(self.name).strip() or "Marker"
        self.color = str(self.color)
        self.comment = str(self.comment)


@dataclass
class MarkerLane:
    """Sorted timeline lane of standalone point :class:`Marker` items."""

    markers: list[Marker] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.markers.sort(key=lambda m: float(m.beat))

    def add(
        self,
        beat: float | Marker,
        name: str = "Marker",
        *,
        color: str = "",
        comment: str = "",
    ) -> Marker:
        """Append a point marker and keep the lane sorted by beat."""
        m = (
            beat
            if isinstance(beat, Marker)
            else Marker(beat=beat, name=name, color=color, comment=comment)
        )
        self.markers.append(m)
        self.markers.sort(key=lambda item: float(item.beat))
        return m

    def insert_time(self, at_beat: float, delta_beats: float) -> MarkerLane:
        at_b = float(at_beat)
        delta_b = float(delta_beats)
        if delta_b <= 0.0:
            return self
        for m in self.markers:
            if float(m.beat) >= at_b - 1e-9:
                m.beat = float(m.beat) + delta_b
        self.markers.sort(key=lambda item: float(item.beat))
        return self

    def delete_range(self, start_beat: float, end_beat: float) -> MarkerLane:
        s_b = float(start_beat)
        e_b = float(end_beat)
        delta_b = e_b - s_b
        if delta_b <= 0.0:
            return self
        kept: list[Marker] = []
        for m in self.markers:
            b = float(m.beat)
            if s_b <= b < e_b:
                continue
            if b >= e_b - 1e-9:
                m.beat = max(0.0, b - delta_b)
            kept.append(m)
        self.markers = kept
        self.markers.sort(key=lambda item: float(item.beat))
        return self


@dataclass
class Playlist:
    """Arrangement container: clips per Track, a Sections lane, a Marker lane, and a Chord Lane."""

    clips_by_track: dict[str, list[Clip]] = field(default_factory=dict)
    sections: SectionsLane = field(default_factory=SectionsLane)
    markers: MarkerLane = field(default_factory=MarkerLane)
    chord_lane: ChordLane = field(default_factory=ChordLane)
    key_map: KeyMap = field(default_factory=KeyMap)
    take_lanes: dict[str, Any] = field(default_factory=dict)
    comp_groups: dict[str, Any] = field(default_factory=dict)

    if TYPE_CHECKING:

        def __init__(
            self,
            clips_by_track: dict[str, list[Clip]] = ...,
            sections: SectionsLane | list[Section] = ...,
            markers: MarkerLane | list[Marker] = ...,
            chord_lane: ChordLane | list[ChordBlock] = ...,
            key_map: KeyMap | list[KeyMarker] = ...,
            take_lanes: dict[str, Any] = ...,
            comp_groups: dict[str, Any] = ...,
        ) -> None: ...

    def __post_init__(self) -> None:
        if isinstance(self.sections, list):
            self.sections = SectionsLane(sections=list(self.sections))
        if isinstance(self.markers, list):
            self.markers = MarkerLane(markers=list(self.markers))
        if isinstance(self.chord_lane, list):
            self.chord_lane = ChordLane(blocks=list(self.chord_lane))
        if isinstance(self.key_map, list):
            self.key_map = KeyMap(markers=list(self.key_map))
        for name in self.clips_by_track:
            self.clips_by_track[name].sort(key=lambda c: float(c.start_beat))

    def clone(self) -> Playlist:
        """Return an independent deep copy of this Playlist, preserving intra-playlist Pattern identity."""
        return copy.deepcopy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> Playlist:
        cls = type(self)
        cloned = cls.__new__(cls)
        memo[id(self)] = cloned
        cloned.clips_by_track = copy.deepcopy(self.clips_by_track, memo)
        cloned.sections = copy.deepcopy(self.sections, memo)
        cloned.markers = copy.deepcopy(self.markers, memo)
        cloned.chord_lane = copy.deepcopy(self.chord_lane, memo)
        cloned.key_map = copy.deepcopy(self.key_map, memo)
        cloned.take_lanes = copy.deepcopy(self.take_lanes, memo)
        cloned.comp_groups = copy.deepcopy(self.comp_groups, memo)
        return cloned

    def insert_time(
        self,
        at_beat: float,
        delta_beats: float,
        *,
        tracks: set[str] | None = None,
    ) -> Playlist:
        """Shift clips (and global lanes when ``tracks is None``) forward by ``delta_beats`` at ``at_beat``."""
        at_b = float(at_beat)
        delta_b = float(delta_beats)
        if delta_b <= 0.0:
            return self
        for t_name, clips in self.clips_by_track.items():
            if tracks is not None and t_name not in tracks:
                continue
            for clip in clips:
                if float(clip.start_beat) >= at_b - 1e-9:
                    clip.start_beat = float(clip.start_beat) + delta_b
            clips.sort(key=lambda c: float(c.start_beat))
        if tracks is None:
            for sec in self.sections.sections:
                if float(sec.start_beat) >= at_b - 1e-9:
                    sec.start_beat = float(sec.start_beat) + delta_b
            self.markers.insert_time(at_b, delta_b)
            for blk in self.chord_lane.blocks:
                if float(blk.start_beat) >= at_b - 1e-9:
                    blk.start_beat = float(blk.start_beat) + delta_b
            from dataclasses import replace as _dc_replace

            self.key_map.markers = [
                _dc_replace(km, start_beat=float(km.start_beat) + delta_b)
                if float(km.start_beat) >= at_b - 1e-9
                else km
                for km in self.key_map.markers
            ]
        return self

    def delete_range(
        self,
        start_beat: float,
        end_beat: float,
        *,
        tracks: set[str] | None = None,
    ) -> Playlist:
        """Delete ``[start_beat, end_beat)`` from clips (and global lanes when ``tracks is None``) and close the gap."""
        s_b = float(start_beat)
        e_b = float(end_beat)
        delta_b = e_b - s_b
        if delta_b <= 0.0:
            return self
        for t_name, clips in list(self.clips_by_track.items()):
            if tracks is not None and t_name not in tracks:
                continue
            kept: list[Clip] = []
            for clip in clips:
                c_start = float(clip.start_beat)
                c_end = float(getattr(clip, "end_beat", c_start))
                if c_start >= s_b - 1e-9 and c_end <= e_b + 1e-9:
                    continue
                if c_start >= e_b - 1e-9:
                    clip.start_beat = max(0.0, c_start - delta_b)
                elif (
                    c_start < s_b
                    and c_end > s_b
                    and isinstance(clip, (PatternClip, AudioClip))
                    and clip.length_beats is not None
                ):
                    cut = min(c_end, e_b) - s_b
                    clip.length_beats = max(1e-4, float(clip.length_beats) - cut)
                kept.append(clip)
            kept.sort(key=lambda c: float(c.start_beat))
            self.clips_by_track[t_name] = kept
        if tracks is None:
            kept_secs: list[Section] = []
            for sec in self.sections.sections:
                ss = float(sec.start_beat)
                se = ss + float(sec.length_beats)
                if ss >= s_b - 1e-9 and se <= e_b + 1e-9:
                    continue
                if ss >= e_b - 1e-9:
                    sec.start_beat = max(0.0, ss - delta_b)
                elif ss < s_b and se > s_b:
                    cut = min(se, e_b) - s_b
                    sec.length_beats = max(1e-4, float(sec.length_beats) - cut)
                kept_secs.append(sec)
            self.sections.sections = kept_secs
            self.markers.delete_range(s_b, e_b)
            kept_chords: list[ChordBlock] = []
            for blk in self.chord_lane.blocks:
                bs = float(blk.start_beat)
                be = bs + float(blk.duration_beats)
                if bs >= s_b - 1e-9 and be <= e_b + 1e-9:
                    continue
                if bs >= e_b - 1e-9:
                    blk.start_beat = max(0.0, bs - delta_b)
                kept_chords.append(blk)
            self.chord_lane.blocks = kept_chords
            from dataclasses import replace as _dc_replace

            kept_keys: list[KeyMarker] = []
            for km in self.key_map.markers:
                ks = float(km.start_beat)
                if s_b <= ks < e_b:
                    continue
                if ks >= e_b - 1e-9:
                    km = _dc_replace(km, start_beat=max(0.0, ks - delta_b))
                kept_keys.append(km)
            self.key_map.markers = kept_keys
        return self

    @property
    def chordlane(self) -> ChordLane:  # deprecated alias spelling
        warnings.warn(
            "Playlist.chordlane is deprecated; use Playlist.chord_lane instead.",
            VibewhlDeprecationWarning,
            stacklevel=2,
        )
        return self.chord_lane  # type: ignore[return-value]

    @chordlane.setter
    def chordlane(self, value: ChordLane) -> None:
        warnings.warn(
            "Playlist.chordlane is deprecated; use Playlist.chord_lane instead.",
            VibewhlDeprecationWarning,
            stacklevel=2,
        )
        self.chord_lane = value

    # -- clips ------------------------------------------------------------
    def add_clip(
        self,
        track_name: str | Clip | None = None,
        clip: Clip | str | None = None,
        *,
        track: str | None = None,
    ) -> Clip:
        """Place `clip` on `track_name`'s lane.

        Canonical forms::

            playlist.add_clip("lead", clip)
            playlist.add_clip(clip, track="lead")
        """
        resolved_track, resolved_clip = _resolve_add_clip_args(
            track_name, clip, track, method_name="Playlist.add_clip"
        )
        lst = self.clips_by_track.setdefault(resolved_track, [])
        lst.append(resolved_clip)
        lst.sort(key=lambda c: float(c.start_beat))
        return resolved_clip

    def clips_for(self, track_name: str) -> list[Clip]:
        return list(self.clips_by_track.get(track_name, []))

    def add_session_player(
        self,
        track_name: str,
        player: Any,
        *,
        context: Any | None = None,
        start_beat: float = 0.0,
        duration_beats: float | None = None,
        tempo_bpm: float = 120.0,
        beats_per_bar: float = 4.0,
        groove_swing: float = 0.0,
        key_root: int = 60,
        scale_intervals: tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11),
        name: str | None = None,
        replace_existing: bool = False,
    ) -> PatternClip:
        """Generate a Pattern from a :class:`SessionPlayer` and place it as a :class:`PatternClip`.

        If ``context`` is omitted, an :class:`ArrangementContext` is built from
        this playlist's ``chord_lane`` and ``sections``.
        """
        from vibewhl.core.session_players import ArrangementContext, SessionPlayer

        if not isinstance(player, SessionPlayer) and not callable(
            getattr(player, "generate", None)
        ):
            raise TypeValidationError(
                f"Playlist.add_session_player expects a SessionPlayer with generate(), "
                f"got {type(player).__name__}"
            )
        sb = float(start_beat)
        if not math.isfinite(sb) or sb < 0.0:
            raise ParameterValidationError(
                f"start_beat must be finite and >= 0, got {start_beat}",
                parameter="start_beat",
                value=start_beat,
            )
        if duration_beats is not None and (
            not math.isfinite(float(duration_beats)) or float(duration_beats) <= 0.0
        ):
            raise ParameterValidationError(
                f"duration_beats must be finite and > 0, got {duration_beats}",
                parameter="duration_beats",
                value=duration_beats,
            )
        ctx = context
        if ctx is None:
            ctx_total = (
                sb + float(duration_beats) if duration_beats is not None else None
            )
            ctx = ArrangementContext.from_playlist(
                self,
                tempo_bpm=float(tempo_bpm),
                beats_per_bar=float(beats_per_bar),
                total_beats=ctx_total,
                groove_swing=float(groove_swing),
                key_root=int(key_root),
                scale_intervals=tuple(int(i) for i in scale_intervals),
            )
        pattern = player.generate(ctx, start_beat=sb, duration_beats=duration_beats)
        if sb > 0.0:
            # Shift generated pattern events back to clip-relative beat 0 so PatternClip
            # places them at `start_beat` without double-offsetting while preserving
            # harmonic/section lookups performed at `start_beat`.
            shifted_notes = [
                n.model_copy(
                    deep=True, update={"start_beat": max(0.0, n.start_beat - sb)}
                )
                for n in pattern.notes
            ]
            shifted_tracks = {
                k: [
                    n.model_copy(
                        deep=True, update={"start_beat": max(0.0, n.start_beat - sb)}
                    )
                    for n in v
                ]
                for k, v in pattern.tracks.items()
            }
            shifted_cc = [
                e.model_copy(deep=True, update={"beat": max(0.0, e.beat - sb)})
                for e in pattern.cc_events
            ]
            shifted_bends = [
                pb.model_copy(deep=True, update={"beat": max(0.0, pb.beat - sb)})
                for pb in pattern.pitch_bends
            ]
            shifted_at = [
                at.model_copy(deep=True, update={"beat": max(0.0, at.beat - sb)})
                for at in pattern.aftertouch_events
            ]
            shifted_poly = [
                pt.model_copy(deep=True, update={"beat": max(0.0, pt.beat - sb)})
                for pt in pattern.polytouch_events
            ]
            pattern = Pattern(
                notes=shifted_notes,
                name=pattern.name,
                cc_events=shifted_cc,
                pitch_bends=shifted_bends,
                aftertouch_events=shifted_at,
                polytouch_events=shifted_poly,
                length_beats=pattern.length_beats,
                tracks=shifted_tracks,
            )
        clip = PatternClip(
            pattern=pattern,
            start_beat=sb,
            track_lane=name,
        )
        if replace_existing:
            self.clips_by_track[str(track_name)] = [clip]
        else:
            self.add_clip(str(track_name), clip)
        return clip

    def add_take_lane(self, track_name: str, lane: Any) -> Any:
        """Attach a :class:`TakeLane` to ``track_name`` for live comp resolution."""
        if not callable(getattr(lane, "flatten", None)):
            raise TypeValidationError(
                f"Playlist.add_take_lane expects a TakeLane with flatten(), got {type(lane).__name__}"
            )
        self.take_lanes[str(track_name)] = lane
        return lane

    def take_lane_for(self, track_name: str) -> Any | None:
        """Return the :class:`TakeLane` attached to ``track_name``, or ``None``."""
        return self.take_lanes.get(str(track_name))

    def flatten_take_lane(
        self,
        track_name: str,
        *,
        timeline: Timeline | None = None,
        replace: bool = False,
    ) -> list[AudioClip | PatternClip]:
        """Flatten ``track_name``'s TakeLane into standard :class:`AudioClip` or :class:`PatternClip` objects.

        If ``replace=True``, removes the TakeLane and inserts the flattened clips
        into ``clips_by_track[track_name]``.
        """
        lane = self.take_lanes.get(str(track_name))
        if lane is None:
            return []
        try:
            sig = inspect.signature(lane.flatten)
            if "sections" in sig.parameters:
                flattened: list[AudioClip | PatternClip] = list(
                    lane.flatten(timeline=timeline, sections=self.sections)
                )
            else:
                flattened = list(lane.flatten(timeline=timeline))
        except (TypeError, ValueError):
            flattened = list(lane.flatten(timeline=timeline))
        if replace:
            del self.take_lanes[str(track_name)]
            lst = self.clips_by_track.setdefault(str(track_name), [])
            lst.extend(flattened)
            lst.sort(key=lambda c: float(c.start_beat))
        return flattened

    def add_comp_group(self, group: Any) -> Any:
        """Register a :class:`PhaseLockedCompGroup` on this playlist."""
        if not callable(getattr(group, "flatten", None)) or not getattr(
            group, "name", ""
        ):
            raise TypeValidationError(
                f"Playlist.add_comp_group expects a PhaseLockedCompGroup, got {type(group).__name__}"
            )
        self.comp_groups[str(group.name)] = group
        return group

    def get_comp_group(self, name: str) -> Any | None:
        """Return the :class:`PhaseLockedCompGroup` registered under ``name``, or ``None``."""
        return self.comp_groups.get(str(name))

    def flatten_comp_group(
        self,
        name: str,
        *,
        timeline: Timeline,
        replace: bool = False,
        quantize_grid_beats: float | None = None,
        quantize_strength: float = 1.0,
    ) -> dict[str, list[AudioClip | PatternClip]]:
        """Flatten all tracks in comp group ``name`` synchronously."""
        group = self.comp_groups.get(str(name))
        if group is None:
            raise ParameterValidationError(
                f"Unknown comp group {name!r}.",
                parameter="name",
                value=name,
            )
        flattened: dict[str, list[AudioClip | PatternClip]] = group.flatten(
            self.take_lanes,
            timeline,
            quantize_grid_beats=quantize_grid_beats,
            quantize_strength=quantize_strength,
        )
        if replace:
            for tname, clips in flattened.items():
                self.take_lanes.pop(tname, None)
                lst = self.clips_by_track.setdefault(tname, [])
                lst.extend(clips)
                lst.sort(key=lambda c: float(c.start_beat))
        return flattened

    def remove_clip(
        self, track_name: str | Clip, clip: Clip | int | str | None = None
    ) -> Clip:
        """Remove and return `clip` (object or index) from `track_name`'s lane."""
        if isinstance(track_name, Clip):
            if not isinstance(clip, str):
                raise TypeValidationError(
                    "remove_clip(clip, track_name) requires the track name as second argument"
                )
            track_name, clip = clip, track_name  # type: ignore[assignment]
        if track_name not in self.clips_by_track:
            raise LookupValidationError(f"Unknown track '{track_name}' in Playlist")
        lst = self.clips_by_track[track_name]
        if isinstance(clip, int) and not isinstance(clip, bool):
            return lst.pop(clip)
        if isinstance(clip, Clip):
            for i, c in enumerate(lst):
                if c is clip:
                    return lst.pop(i)
            for i, c in enumerate(lst):
                if c == clip:
                    return lst.pop(i)
            raise ParameterValidationError(f"Clip not found on track '{track_name}'")
        raise TypeValidationError(
            f"remove_clip() expected a Clip or int index, got {type(clip).__name__}"
        )

    def clear_clips(self, track_name: str | None = None) -> int:
        """Remove all clips for `track_name` (or all tracks if None); returns count removed."""
        if track_name is None:
            removed = sum(len(lst) for lst in self.clips_by_track.values())
            for lst in self.clips_by_track.values():
                lst.clear()
            return removed
        track_clips = self.clips_by_track.get(track_name)
        if track_clips is None:
            return 0
        removed = len(track_clips)
        track_clips.clear()
        return removed

    def extract_chords_from_clip(
        self,
        track_name: str,
        clip_index: int = 0,
        *,
        timeline: Timeline | None = None,
        apply: bool = False,
        **kwargs: Any,
    ) -> ChordLane:
        """Non-destructively extract a :class:`ChordLane` from an AudioClip or PatternClip on ``track_name``."""
        clips = self.clips_for(track_name)
        if not clips:
            raise LookupValidationError(f"Track {track_name!r} has no clips")
        if clip_index < -len(clips) or clip_index >= len(clips):
            raise LookupValidationError(
                f"clip_index {clip_index} out of range for track {track_name!r} ({len(clips)} clips)"
            )
        clip = clips[clip_index]
        if isinstance(clip, AudioClip):
            lane = clip.extract_chords(timeline=timeline, **kwargs)
        elif isinstance(clip, PatternClip):
            lane = ChordLane.from_pattern(clip.pattern, track=clip.track_lane, **kwargs)
            if abs(float(clip.start_beat)) > 1e-12 and lane.blocks:
                lane = ChordLane(
                    blocks=[
                        ChordBlock(
                            start_beat=b.start_beat + float(clip.start_beat),
                            duration_beats=b.duration_beats,
                            chord=b.chord,
                        )
                        for b in lane.blocks
                    ]
                )
        else:
            raise TypeValidationError(
                f"extract_chords_from_clip() requires AudioClip or PatternClip, got {type(clip).__name__}"
            )
        if apply:
            self.chords = lane
        return lane

    def normalize_clips(
        self,
        target_dbfs: float = -1.0,
        *,
        mode: Literal["peak", "lufs", "rms", "true_peak"] = "peak",
        target: float | None = None,
        max_true_peak_dbtp: float | None = None,
        tracks: Sequence[str] | set[str] | None = None,
        common_gain: bool = False,
        per_track: bool = False,
        include_muted: bool = False,
    ) -> dict[str, int]:
        """Non-destructively normalize ``AudioClip.gain_db`` across playlist tracks.

        When ``common_gain=False`` (default), each eligible clip is normalized
        independently. When ``common_gain=True``, a single uniform dB offset is
        computed from ``measured_level_db + clip.gain_db`` across all eligible clips
        (or per track when ``per_track=True``) so relative clip balance is preserved
        and repeated calls are idempotent; if ``max_true_peak_dbtp`` is set, the
        offset is clamped so no clip in the group exceeds that true-peak ceiling.
        Returns a mapping of track name to number of normalized clips.
        """
        from vibewhl.core._loudness import (
            compute_normalize_gain_db_array,
            measure_level_db_array,
            measure_true_peak_dbtp_array,
            validate_normalize_mode,
        )

        v_mode = validate_normalize_mode(mode)
        eff_target = _validate_finite_float(
            "target" if target is not None else "target_dbfs",
            target if target is not None else target_dbfs,
        )
        tp_cap = (
            _validate_finite_float("max_true_peak_dbtp", max_true_peak_dbtp)
            if max_true_peak_dbtp is not None
            else None
        )
        track_filter = set(tracks) if tracks is not None else None
        counts: dict[str, int] = {}

        if not common_gain:
            for t_name, clips in self.clips_by_track.items():
                if track_filter is not None and t_name not in track_filter:
                    continue
                updated = 0
                for idx, clip in enumerate(clips):
                    if not isinstance(clip, AudioClip):
                        continue
                    if clip.mute and not include_muted:
                        continue
                    assert isinstance(clip.source, AudioBuffer)
                    new_gain = compute_normalize_gain_db_array(
                        clip._trimmed_data_view(),
                        eff_target,
                        clip.source.sample_rate,
                        mode=v_mode,
                        max_true_peak_dbtp=tp_cap,
                    )
                    if new_gain is not None:
                        new_clip = dataclasses.replace(clip, gain_db=float(new_gain))
                        new_clip.source_path = clip.source_path
                        clips[idx] = new_clip
                        updated += 1
                if updated:
                    counts[t_name] = updated
            return counts

        # Common-gain mode: group either per-track or globally across selected tracks.
        groups: list[list[tuple[str, int, AudioClip]]] = []
        if per_track:
            for t_name, clips in self.clips_by_track.items():
                if track_filter is not None and t_name not in track_filter:
                    continue
                grp: list[tuple[str, int, AudioClip]] = [
                    (t_name, idx, clip)
                    for idx, clip in enumerate(clips)
                    if isinstance(clip, AudioClip) and (include_muted or not clip.mute)
                ]
                if grp:
                    groups.append(grp)
        else:
            all_grp: list[tuple[str, int, AudioClip]] = []
            for t_name, clips in self.clips_by_track.items():
                if track_filter is not None and t_name not in track_filter:
                    continue
                for idx, clip in enumerate(clips):
                    if isinstance(clip, AudioClip) and (include_muted or not clip.mute):
                        all_grp.append((t_name, idx, clip))
            if all_grp:
                groups.append(all_grp)

        for grp in groups:
            measured_items: list[tuple[str, int, AudioClip, float, np.ndarray]] = []
            for t_name, idx, clip in grp:
                assert isinstance(clip.source, AudioBuffer)
                view = clip._trimmed_data_view()
                raw_lvl = measure_level_db_array(
                    view, clip.source.sample_rate, mode=v_mode
                )
                if np.isfinite(raw_lvl):
                    measured_items.append((t_name, idx, clip, raw_lvl, view))
            if not measured_items:
                continue
            ref_level = max(
                raw_lvl + float(clip.gain_db)
                for _, _, clip, raw_lvl, _ in measured_items
            )
            delta_db = eff_target - ref_level
            if tp_cap is not None:
                for _, _, clip, raw_lvl, view in measured_items:
                    assert isinstance(clip.source, AudioBuffer)
                    raw_tp = (
                        raw_lvl
                        if v_mode == "true_peak"
                        else measure_true_peak_dbtp_array(
                            view, clip.source.sample_rate, oversample=8, quality="VHQ"
                        )
                    )
                    if np.isfinite(raw_tp):
                        max_allowed_delta = tp_cap - (raw_tp + float(clip.gain_db))
                        delta_db = min(delta_db, max_allowed_delta)
            for t_name, idx, clip, _, _ in measured_items:
                new_clip = dataclasses.replace(
                    clip, gain_db=float(clip.gain_db) + float(delta_db)
                )
                new_clip.source_path = clip.source_path
                self.clips_by_track[t_name][idx] = new_clip
                counts[t_name] = counts.get(t_name, 0) + 1
        return counts

    def all_clips(self) -> list[tuple[str, Clip]]:
        out: list[tuple[str, Clip]] = []
        for track, clips in self.clips_by_track.items():
            out.extend((track, c) for c in clips)
        out.sort(key=lambda tc: (float(tc[1].start_beat), tc[0]))
        return out

    # -- sections / chords --------------------------------------------------
    def add_section(
        self, name: str, start_beat: float, length_beats: float, *, mute: bool = False
    ) -> Section:
        return self.sections.add_section(name, start_beat, length_beats, mute=mute)  # type: ignore[attr-defined]

    def add_chord(
        self, start_beat: float, chord: Chord | str, duration_beats: float
    ) -> ChordBlock:
        return self.chord_lane.add_chord(start_beat, chord, duration_beats)  # type: ignore[attr-defined]

    def chord_at(self, beat: float) -> Chord | None:
        return self.chord_lane.chord_at(beat)  # type: ignore[attr-defined]

    def add_key_marker(
        self,
        start_beat: float,
        tonic: str,
        mode: str = "major",
        *,
        label: str = "",
        tuning: Any = None,
    ) -> KeyMarker:
        return self.key_map.add(start_beat, tonic, mode, label=label, tuning=tuning)  # type: ignore[attr-defined]

    def key_at(self, beat: float) -> Key | None:
        return self.key_map.key_at(beat)  # type: ignore[attr-defined]

    def mute_section(self, name: str, mute: bool = True) -> Section:
        return self.sections.mute_section(name, mute=mute)  # type: ignore[attr-defined]

    def remove_section(self, name: str, *, remove_clips: bool = False) -> Section:
        """Remove and return the named Section; optionally drop clips/chords/key markers in its beat range."""
        sec = self.sections.remove_section(name)  # type: ignore[attr-defined]
        if remove_clips:
            lo, hi = float(sec.start_beat), float(sec.end_beat)
            for clips in self.clips_by_track.values():
                clips[:] = [c for c in clips if not (lo <= float(c.start_beat) < hi)]
            chord_lane: ChordLane = self.chord_lane  # type: ignore[assignment]
            chord_lane.blocks = [
                b for b in chord_lane.blocks if not (lo <= b.start_beat < hi)
            ]
            key_map: KeyMap = self.key_map  # type: ignore[assignment]
            key_map.markers = [
                m for m in key_map.markers if not (lo <= float(m.start_beat) < hi)
            ]
        return sec

    def remove_chord(self, chord: ChordBlock | float) -> ChordBlock:
        """Remove and return a ChordBlock from the ChordLane."""
        return self.chord_lane.remove_chord(chord)  # type: ignore[attr-defined]

    def duplicate_section(
        self, name: str, *, new_name: str | None = None, at_beat: float | None = None
    ) -> Section:
        """Duplicate a section *with its clips and chord blocks* to right after it (or `at_beat`).

        Default placement inserts (later content shifts right by the section
        length, mirroring SectionsLane); explicit `at_beat` copies in place.
        """
        lane: SectionsLane = self.sections  # type: ignore[assignment]
        orig = lane.get(name)
        orig_start, orig_end = float(orig.start_beat), float(orig.end_beat)
        new_sec = lane.duplicate_section(name, new_name=new_name, at_beat=at_beat)
        delta = new_sec.start_beat - orig_start
        insert_shift = float(orig.length_beats) if at_beat is None else 0.0
        for clips in self.clips_by_track.values():
            for c in clips:
                if insert_shift and float(c.start_beat) >= orig_end:
                    c.start_beat = float(c.start_beat) + insert_shift
            copies = [
                _copy_clip_shifted(c, float(c.start_beat) + delta)
                for c in clips
                if orig_start <= float(c.start_beat) < orig_end
            ]
            if copies:
                clips.extend(copies)
                clips.sort(key=lambda c: float(c.start_beat))
        chord_lane: ChordLane = self.chord_lane  # type: ignore[assignment]
        if insert_shift:
            for b in chord_lane.blocks:
                if b.start_beat >= orig_end:
                    b.start_beat += insert_shift
        chord_lane.blocks.extend(
            ChordBlock(
                start_beat=b.start_beat + delta,
                duration_beats=b.duration_beats,
                chord=b.chord,
            )
            for b in list(chord_lane.blocks)
            if orig_start <= b.start_beat < orig_end
        )
        chord_lane.blocks.sort(key=lambda b: b.start_beat)
        key_map: KeyMap = self.key_map  # type: ignore[assignment]
        if key_map.markers:
            updated_km: list[KeyMarker] = []
            for m in key_map.markers:
                if insert_shift and m.start_beat >= orig_end:
                    updated_km.append(
                        dataclasses.replace(m, start_beat=m.start_beat + insert_shift)
                    )
                else:
                    updated_km.append(m)
            for m in list(key_map.markers):
                if orig_start <= m.start_beat < orig_end:
                    updated_km.append(
                        dataclasses.replace(m, start_beat=m.start_beat + delta)
                    )
            updated_km.sort(key=lambda m: m.start_beat)
            key_map.markers = updated_km
        return new_sec

    def reorder_sections(self, order: list[str]) -> SectionsLane:
        """Reorder sections and move their clips/chord blocks with them (gaps collapse)."""
        lane: SectionsLane = self.sections  # type: ignore[assignment]
        old_starts = {s.name: s.start_beat for s in lane.sections}
        old_lengths = {s.name: s.length_beats for s in lane.sections}
        lane.reorder_sections(
            list(order)
        )  # validates full coverage and packs start_beat
        new_starts = {s.name: s.start_beat for s in lane.sections}

        def _remap(beat: float) -> float:
            for sec_name, old_start in old_starts.items():
                if old_start <= beat < old_start + old_lengths[sec_name]:
                    return beat + (new_starts[sec_name] - old_start)
            return beat

        for clips in self.clips_by_track.values():
            for c in clips:
                c.start_beat = _remap(float(c.start_beat))
            clips.sort(key=lambda c: float(c.start_beat))
        chord_lane: ChordLane = self.chord_lane  # type: ignore[assignment]
        for b in chord_lane.blocks:
            b.start_beat = _remap(b.start_beat)
        chord_lane.blocks.sort(key=lambda b: b.start_beat)
        key_map: KeyMap = self.key_map  # type: ignore[assignment]
        if key_map.markers:
            key_map.markers = sorted(
                (
                    dataclasses.replace(m, start_beat=_remap(m.start_beat))
                    for m in key_map.markers
                ),
                key=lambda m: m.start_beat,
            )
        return lane

    def slice_range(
        self,
        start_beat: float,
        end_beat: float,
        timeline: Timeline | None = None,
        *,
        preserve_warp: bool = False,
    ) -> Playlist:
        """New Playlist containing only ``[start_beat, end_beat)``, rebased to beat 0.

        Pattern clips are rebaked from their expanded notes; audio clips are
        re-trimmed (beat->second conversion uses `timeline`, default 120 BPM).
        """
        tl = timeline or Timeline()
        ws, we = float(start_beat), float(end_beat)
        if we <= ws:
            raise ParameterValidationError(
                f"slice_range requires end > start, got [{ws}, {we})"
            )
        out = Playlist(sections=self.sections.slice_range(ws, we))  # type: ignore[attr-defined]
        for track, clips in self.clips_by_track.items():
            for clip in clips:
                if clip.mute:
                    continue
                cs = float(clip.start_beat)
                ce = (
                    float(clip.end_beat_for(tl))
                    if isinstance(clip, AudioClip)
                    else float(clip.end_beat)
                )
                lo, hi = max(cs, ws), min(ce, we)
                if hi <= lo:
                    continue
                if isinstance(clip, PatternClip):
                    notes, cc, bends = expand_pattern_clip(
                        clip,
                        chord_lane=self.chord_lane,  # type: ignore[arg-type]
                        follow_chords=clip.follow_chords,
                        key_map=self.key_map,  # type: ignore[arg-type]
                        follow_key=clip.follow_key,
                        key_mode=clip.key_mode,
                        track_name=track,
                        meter_map=tl.meter_map,
                    )
                    sliced = slice_notes_to_window(notes, lo, hi)
                    sliced_cc = [
                        e.model_copy(deep=True, update={"beat": e.beat - lo})
                        for e in cc
                        if lo <= e.beat < hi
                    ]
                    sliced_bends = [
                        e.model_copy(deep=True, update={"beat": e.beat - lo})
                        for e in bends
                        if lo <= e.beat < hi
                    ]
                    new_pattern = Pattern(
                        notes=sliced,
                        name=clip.pattern.name
                        if isinstance(clip.pattern, Pattern)
                        else "",
                        cc_events=sliced_cc,
                        pitch_bends=sliced_bends,
                    )
                    out.add_clip(
                        track,
                        PatternClip(
                            pattern=new_pattern,
                            start_beat=lo - ws,
                            length_beats=hi - lo,
                            follow_chords=False,
                        ),
                    )
                elif isinstance(clip, AudioClip):
                    if clip.loop:
                        raise ParameterValidationError(
                            "Playlist.slice_range() does not yet support looped "
                            f"AudioClip at start_beat={clip.start_beat} on track '{track}'"
                        )
                    assert isinstance(clip.source, AudioBuffer)
                    if clip.beat_warp_markers:
                        src_t, dst_b = _validate_warp_markers(
                            clip.beat_warp_markers,
                            label="AudioClip beat_warp_markers",
                        )
                        audible_lo = max(lo, cs + float(dst_b[0]))
                        audible_hi = min(hi, cs + float(dst_b[-1]))
                        if audible_hi <= audible_lo:
                            continue
                        rel_lo = audible_lo - cs
                        rel_hi = audible_hi - cs
                        src_lo = float(np.interp(rel_lo, dst_b, src_t))
                        src_hi = float(np.interp(rel_hi, dst_b, src_t))
                        sliced_markers: list[tuple[float, float]] = [(0.0, 0.0)]
                        for s_m, b_m in clip.beat_warp_markers:
                            if rel_lo < b_m < rel_hi:
                                sliced_markers.append((s_m - src_lo, b_m - rel_lo))
                        sliced_markers.append((src_hi - src_lo, rel_hi - rel_lo))
                        trimmed = _trim_audio_clip_interval(
                            clip,
                            start_beat=audible_lo - ws,
                            src_lo=src_lo,
                            src_hi=src_hi,
                            beat_warp_markers=sliced_markers,
                            length_beats=hi - audible_lo
                            if clip.length_beats is not None or hi > audible_hi
                            else None,
                        )
                        if trimmed is not None:
                            out.add_clip(track, trimmed)
                        continue
                    if clip.follow_tempo and clip.source_bpm is not None:
                        natural_beats = (
                            clip._trimmed_seconds
                            * (float(clip.source_bpm) / 60.0)
                            / float(clip.stretch_rate)
                        )
                        audible_end_beat = cs + natural_beats
                        audible_hi = min(hi, audible_end_beat)
                        if audible_hi <= lo:
                            continue
                        sec_per_beat_src = (60.0 / float(clip.source_bpm)) * float(
                            clip.stretch_rate
                        )
                        pre_src = (lo - cs) * sec_per_beat_src
                        post_src = (audible_end_beat - audible_hi) * sec_per_beat_src
                        trimmed = _trim_audio_clip_insets(
                            clip,
                            start_beat=lo - ws,
                            pre_src=pre_src,
                            post_src=post_src,
                            warp_markers=None,
                            length_beats=hi - lo
                            if clip.length_beats is not None or hi > audible_hi
                            else None,
                        )
                        if trimmed is not None:
                            out.add_clip(track, trimmed)
                        continue
                    if clip.warp_markers:
                        if clip.warp_units == "beats" or preserve_warp:
                            if clip.warp_units == "beats":
                                rel_start = max(0.0, lo - cs)
                                rel_end = max(rel_start, hi - cs)
                                warp_units = "beats"
                            else:
                                clip_start_sec = tl.beats_to_seconds(cs)
                                rel_start = max(
                                    0.0, tl.beats_to_seconds(lo) - clip_start_sec
                                )
                                rel_end = max(
                                    rel_start, tl.beats_to_seconds(hi) - clip_start_sec
                                )
                                warp_units = "seconds"
                            src_lo, src_hi, rebased = rebase_warp_markers(
                                clip.warp_markers, rel_start, rel_end
                            )
                            if len(rebased) < 2 or src_hi <= src_lo:
                                continue
                            trimmed = _trim_audio_clip_interval(
                                clip,
                                start_beat=lo - ws,
                                src_lo=src_lo,
                                src_hi=src_hi,
                                warp_markers=rebased,
                                warp_units=warp_units,
                                length_beats=hi - lo,
                            )
                            if trimmed is not None:
                                out.add_clip(track, trimmed)
                            continue
                        rendered = clip.render_segment(tl)
                        clip_start_sec = tl.beats_to_seconds(cs)
                        rel_start_sec = max(
                            0.0, tl.beats_to_seconds(lo) - clip_start_sec
                        )
                        rel_end_sec = max(
                            rel_start_sec, tl.beats_to_seconds(hi) - clip_start_sec
                        )
                        s0 = max(
                            0,
                            min(
                                rendered.num_samples,
                                round(rel_start_sec * SAMPLE_RATE),
                            ),
                        )
                        s1 = max(
                            s0,
                            min(
                                rendered.num_samples,
                                round(rel_end_sec * SAMPLE_RATE),
                            ),
                        )
                        if s1 <= s0:
                            continue
                        sliced_buf = AudioBuffer(rendered.data[:, s0:s1].copy())
                        out.add_clip(
                            track,
                            AudioClip(
                                source=sliced_buf,
                                start_beat=lo - ws,
                                trim_start_sec=0.0,
                                trim_end_sec=None,
                                gain_db=0.0,
                                pan=0.0,
                                fade_in_ms=0.0,
                                fade_out_ms=0.0,
                                declick=False,
                                stretch_rate=1.0,
                                reverse=False,
                                warp_markers=None,
                                mute=False,
                                length_beats=None,
                            ),
                        )
                        continue
                    if clip.tempo_sync:
                        src_bpm = clip._effective_source_bpm()
                        if src_bpm is None:
                            raise ParameterValidationError(
                                "AudioClip with tempo_sync=True requires source_bpm to slice"
                            )
                        natural_beats = clip._trimmed_seconds * (src_bpm / 60.0)
                        audible_end_beat = cs + natural_beats
                        audible_hi = min(hi, audible_end_beat)
                        if audible_hi <= lo:
                            continue
                        sec_per_src_beat = 60.0 / src_bpm
                        pre_src = (lo - cs) * sec_per_src_beat
                        post_src = (audible_end_beat - audible_hi) * sec_per_src_beat
                        trimmed = _trim_audio_clip_insets(
                            clip,
                            start_beat=lo - ws,
                            pre_src=pre_src,
                            post_src=post_src,
                            warp_markers=None,
                            source_bpm=src_bpm,
                            length_beats=hi - lo,
                        )
                        if trimmed is not None:
                            out.add_clip(track, trimmed)
                        continue
                    audible_end_sec = tl.beats_to_seconds(
                        cs
                    ) + clip._trimmed_seconds / float(clip.stretch_rate)
                    audible_end_beat = _seconds_to_beats(tl, audible_end_sec)
                    audible_hi = min(hi, audible_end_beat)
                    if audible_hi <= lo:
                        continue
                    pre_src = (
                        tl.beats_to_seconds(lo) - tl.beats_to_seconds(cs)
                    ) * float(clip.stretch_rate)
                    post_src = (
                        tl.beats_to_seconds(audible_end_beat)
                        - tl.beats_to_seconds(audible_hi)
                    ) * float(clip.stretch_rate)
                    trimmed = _trim_audio_clip_insets(
                        clip,
                        start_beat=lo - ws,
                        pre_src=pre_src,
                        post_src=post_src,
                        warp_markers=None,
                        length_beats=hi - lo,
                    )
                    if trimmed is not None:
                        out.add_clip(track, trimmed)
                elif isinstance(clip, AutomationClip):
                    rel_lo = lo - cs
                    lane = clip.resolve_lane(
                        tl, start_beat=rel_lo, end_beat=rel_lo + (hi - lo)
                    )
                    out.add_clip(
                        track,
                        AutomationClip(
                            lane=lane,
                            target=clip.target,
                            start_beat=lo - ws,
                            length_beats=hi - lo,
                        ),
                    )
        chord_lane: ChordLane = self.chord_lane  # type: ignore[assignment]
        for b in chord_lane.blocks:
            lo, hi = max(b.start_beat, ws), min(b.end_beat, we)
            if hi > lo:
                out.chord_lane.add_chord(lo - ws, b.chord, hi - lo)  # type: ignore[attr-defined]
        key_map: KeyMap = self.key_map  # type: ignore[assignment]
        if key_map.markers:
            active_at_ws = key_map.key_at(ws)
            has_exact_ws = any(abs(m.start_beat - ws) <= 1e-9 for m in key_map.markers)
            if active_at_ws is not None and not has_exact_ws:
                out.key_map.add(
                    0.0,
                    active_at_ws.tonic,
                    active_at_ws.mode,
                    tuning=active_at_ws.tuning,
                )  # type: ignore[attr-defined]
            for m in key_map.markers:
                if ws - 1e-9 <= m.start_beat < we:
                    out.key_map.add(  # type: ignore[attr-defined]
                        max(0.0, m.start_beat - ws),
                        m.tonic,
                        m.mode,
                        label=m.label,
                        tuning=m.tuning,
                    )
        return out

    # -- standalone track rendering -----------------------------------------
    def render_audio_clips(
        self,
        track_name: str,
        timeline: Timeline,
        total_samples: int,
        *,
        clips: list[Clip] | None = None,
        overlap_mode: OverlapMode = "crossfade",
        groove_pool: Mapping[str, GrooveTemplate] | None = None,
        default_groove: str | GrooveTemplate | None = None,
        default_groove_timing: float | None = None,
        default_groove_velocity: float | None = None,
    ) -> AudioBuffer:
        """Assemble a track's AudioClips into a placed buffer (standalone Playlist use)."""
        use = [
            c
            for c in (self.clips_for(track_name) if clips is None else clips)
            if isinstance(c, AudioClip)
        ]
        buf = assemble_audio_clips(
            use,
            timeline,
            total_samples,
            overlap_mode=overlap_mode,
            section_muted=lambda c: (
                not self.sections.has_unmuted_overlap(  # type: ignore[attr-defined]
                    float(c.start_beat), float(c.end_beat_for(timeline))
                )
            ),
            groove_pool=groove_pool,
            default_groove=default_groove,
            default_groove_timing=default_groove_timing,
            default_groove_velocity=default_groove_velocity,
        )
        return mask_audio_for_muted_sections(
            buf,
            clip_start_beat=0.0,
            sections=self.sections,  # type: ignore[arg-type]
            timeline=timeline,
        )


def build_anime_structure(
    key: Key,
    *,
    form: str = "tv_size",
    sabi_progression: str = "royal_road",
    verse_progression: str = "komuro",
    prechorus_progression: str = "anisong_prechorus_pr",
    modulation: str | None = "pr",
    chords_per_bar: float = 1.0,
    beats_per_bar: float = 4.0,
) -> tuple[SectionsLane, ChordLane]:
    """Generate a canonical anime OP / J-Pop / idol `(SectionsLane, ChordLane)` skeleton.

    Forms:
    - `'tv_size'`: 48-bar 90s TV-size OP (Intro 4 -> A-melo 16 -> B-melo 8 -> Sabi 16 -> Outro 4).
    - `'full'`: 116-bar full arrangement including D-melo, Ochisabi, and +1 semitone Last Sabi lift.
    """
    if chords_per_bar <= 0 or beats_per_bar <= 0:
        raise ParameterValidationError("chords_per_bar and beats_per_bar must be > 0")

    sections = SectionsLane()
    chords = ChordLane()
    chord_dur = beats_per_bar / chords_per_bar

    def _fill_section(
        name: str, start_beat: float, bars: int, prog: list[Chord]
    ) -> float:
        length_beats = bars * beats_per_bar
        sections.add_section(name, start_beat, length_beats)
        n_slots = round(bars * chords_per_bar)
        for i in range(n_slots):
            chords.add_chord(start_beat + i * chord_dur, prog[i % len(prog)], chord_dur)
        return start_beat + length_beats

    sabi_key = key.modulate(modulation) if modulation else key
    pivot_chords = key.modulation_pivot(modulation)[0] if modulation else []

    a_prog = key.named_progression(verse_progression)
    b_base = key.named_progression(prechorus_progression)
    sabi_prog = sabi_key.named_progression(sabi_progression)
    intro_prog = sabi_prog[:4]

    # Build B-melo with optional modulation pivot in the tail slots
    def _make_b_melo(bars: int) -> list[Chord]:
        n_slots = round(bars * chords_per_bar)
        seq = [b_base[i % len(b_base)] for i in range(n_slots)]
        if pivot_chords and len(pivot_chords) < n_slots:
            seq[-len(pivot_chords) :] = pivot_chords
        return seq

    cursor = 0.0
    form_l = form.strip().lower()
    if form_l == "tv_size":
        cursor = _fill_section("intro", cursor, 4, intro_prog)
        cursor = _fill_section("a_melo", cursor, 16, a_prog)
        cursor = _fill_section("b_melo", cursor, 8, _make_b_melo(8))
        cursor = _fill_section("sabi", cursor, 16, sabi_prog)
        _fill_section(
            "outro",
            cursor,
            4,
            sabi_key.named_progression("backdoor_cadence")
            + [sabi_key.chord_from_roman("Imaj7")],
        )
        return sections, chords

    if form_l == "full":
        last_key = sabi_key.modulate("truck_driver")
        last_pivots, _ = sabi_key.modulation_pivot("truck_driver")
        last_sabi_prog = last_key.named_progression(sabi_progression)
        d_prog = key.named_progression("marunouchi")

        ochisabi_slots = round(8 * chords_per_bar)
        ochi_seq = [sabi_prog[i % len(sabi_prog)] for i in range(ochisabi_slots)]
        if len(last_pivots) < ochisabi_slots:
            ochi_seq[-len(last_pivots) :] = last_pivots

        cursor = _fill_section("intro", cursor, 4, intro_prog)
        cursor = _fill_section("a_melo_1", cursor, 16, a_prog)
        cursor = _fill_section("b_melo_1", cursor, 8, _make_b_melo(8))
        cursor = _fill_section("sabi_1", cursor, 16, sabi_prog)
        cursor = _fill_section("interlude", cursor, 4, intro_prog)
        cursor = _fill_section("a_melo_2", cursor, 8, a_prog)
        cursor = _fill_section("b_melo_2", cursor, 8, _make_b_melo(8))
        cursor = _fill_section("sabi_2", cursor, 16, sabi_prog)
        cursor = _fill_section("d_melo", cursor, 8, d_prog)
        cursor = _fill_section("ochisabi", cursor, 8, ochi_seq)
        cursor = _fill_section("last_sabi", cursor, 16, last_sabi_prog)
        _fill_section(
            "outro",
            cursor,
            4,
            last_key.named_progression("mario_cadence")
            + [last_key.chord_from_roman("Imaj7")],
        )
        return sections, chords

    raise ParameterValidationError(
        f"Unknown anime form {form!r}. Available: 'tv_size', 'full'"
    )
