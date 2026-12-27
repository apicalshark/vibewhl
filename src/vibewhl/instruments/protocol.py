"""Unified InstrumentProtocol, ParameterSpec, and shared pure-Python expressive mixins.

All seven playable instruments (`Synth`, `WavetableSynth`, `SFZInstrument`,
`SoundFont`, `DrumKit`, `SampleInstrument`, `BeatSlicer`) implement
`InstrumentProtocol` and share the pure-Python helpers here for:
- MIDI CC curves (`CC1`, `CC7`, `CC11`, `CC64`, `CC74`)
- Continuous pitch-bend curves and variable-rate resampling
- Microtonal tuning offsets via `TuningProtocol`
- Block-level parameter automation evaluation and post-filter/gain curves
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    _rbj_lowpass_sos,
)
from vibewhl.core.errors import VibewhlDeprecationWarning
from vibewhl.core.params import ParameterSpec
from vibewhl.core.timeline import (
    AftertouchEvent,
    CCEvent,
    NoteEvent,
    PitchBendEvent,
    PolyAftertouchEvent,
    Timeline,
)
from vibewhl.instruments._tuning import hz_to_semitone_offset, resolve_note_hz


@runtime_checkable
class InstrumentProtocol(Protocol):
    """Unified contract satisfied by every playable instrument in ``vibewhl``."""

    def render(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        aftertouch_events: Sequence[AftertouchEvent] | None = None,
        polytouch_events: Sequence[PolyAftertouchEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> AudioBuffer: ...

    def parameter_defaults(self) -> dict[str, float]: ...

    def parameter_specs(self) -> dict[str, ParameterSpec]: ...


@runtime_checkable
class MultiOutInstrumentProtocol(InstrumentProtocol, Protocol):
    """Contract for multi-output instruments (``DrumKit``, ``InstrumentRack``) routing stems to Session buses."""

    def render_stems(
        self,
        notes: Sequence[NoteEvent],
        *,
        timeline: Timeline | None = None,
        duration_beats: float | None = None,
        duration_seconds: float | None = None,
        tail_seconds: float = 0.0,
        default_bus: str = "master",
        cc_events: Sequence[CCEvent] | None = None,
        pitch_bends: Sequence[PitchBendEvent] | None = None,
        aftertouch_events: Sequence[AftertouchEvent] | None = None,
        polytouch_events: Sequence[PolyAftertouchEvent] | None = None,
        tuning: Any | None = None,
        param_automation: Mapping[str, Any] | None = None,
    ) -> dict[str, AudioBuffer]: ...

    def multiout_targets(self) -> tuple[str, ...]: ...

    def multiout_sends(self) -> dict[str, dict[str, float]]: ...


def build_cc_curve(
    cc_events: Sequence[CCEvent] | None,
    controller: int,
    default_val: int,
    tl: Timeline,
    total_samples: int,
    *,
    channel: int | None = None,
    hold_default_before_first: bool = False,
) -> np.ndarray:
    """Build a normalized ``[0.0, 1.0]`` sample-accurate curve for a MIDI CC controller."""
    if total_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    default_norm = float(np.clip(default_val, 0, 127)) / 127.0
    if not cc_events:
        return np.full(total_samples, default_norm, dtype=np.float32)

    pts = sorted(
        [
            (tl.beats_to_samples(c.beat), float(np.clip(c.value, 0, 127)) / 127.0)
            for c in cc_events
            if int(c.controller) == int(controller)
            and (channel is None or int(c.channel) == int(channel))
        ],
        key=lambda x: x[0],
    )
    if not pts:
        return np.full(total_samples, default_norm, dtype=np.float32)

    if hold_default_before_first and pts[0][0] > 0:
        xs = np.array(
            [0, max(0, pts[0][0] - 1)] + [p[0] for p in pts] + [total_samples],
            dtype=np.float64,
        )
        ys = np.array(
            [default_norm, default_norm] + [p[1] for p in pts] + [pts[-1][1]],
            dtype=np.float64,
        )
    else:
        xs = np.array([0] + [p[0] for p in pts] + [total_samples], dtype=np.float64)
        ys = np.array(
            [pts[0][1]] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64
        )
    idx = np.arange(total_samples, dtype=np.float64)
    return np.interp(idx, xs, ys).astype(np.float32)


def extract_sustain_windows(
    cc_events: Sequence[CCEvent] | None,
    tl: Timeline,
    *,
    channel: int | None = None,
) -> tuple[list[int], list[int]]:
    """Return sorted ``(sustain_downs, sustain_ups)`` sample indices for CC64."""
    if not cc_events:
        return [], []
    downs = sorted(
        tl.beats_to_samples(c.beat)
        for c in cc_events
        if int(c.controller) == 64
        and int(c.value) >= 64
        and (channel is None or int(c.channel) == int(channel))
    )
    ups = sorted(
        tl.beats_to_samples(c.beat)
        for c in cc_events
        if int(c.controller) == 64
        and int(c.value) < 64
        and (channel is None or int(c.channel) == int(channel))
    )
    return downs, ups


def extend_for_sustain(
    s_off: int,
    sustain_downs: Sequence[int],
    sustain_ups: Sequence[int],
    total_samples: int,
) -> int:
    """Extend a note-off sample index while CC64 sustain pedal is held."""
    downs_before = [d for d in sustain_downs if d <= s_off]
    if not downs_before:
        return s_off
    last_down = downs_before[-1]
    ups_after = [u for u in sustain_ups if u > last_down]
    if not ups_after:
        return max(s_off, total_samples)
    next_up = ups_after[0]
    return max(s_off, next_up) if next_up > s_off else s_off


def extend_for_sustain_seconds(
    note_end_s: float,
    sustain_downs_s: Sequence[float],
    sustain_ups_s: Sequence[float],
    total_sec: float,
) -> float:
    """Extend ``note_end_s`` in seconds when CC64 sustain pedal is held down at note-off."""
    downs_before = [d for d in sustain_downs_s if d <= note_end_s]
    if not downs_before:
        return note_end_s
    last_down = downs_before[-1]
    ups_after = [u for u in sustain_ups_s if u > last_down]
    if not ups_after:
        return max(note_end_s, total_sec)
    next_up = ups_after[0]
    return max(note_end_s, next_up) if next_up > note_end_s else note_end_s


def max_sustain_end_seconds(
    notes: Sequence[NoteEvent],
    cc_events: Sequence[CCEvent] | None,
    tl: Timeline,
) -> float:
    """Return the latest effective note-off time in seconds, accounting for CC64 sustain releases."""
    if not notes:
        return 0.0
    ch_downs: dict[int, list[float]] = {}
    ch_ups: dict[int, list[float]] = {}
    if cc_events:
        for c in cc_events:
            if int(c.controller) != 64:
                continue
            ch = int(c.channel)
            ev_s = tl.beats_to_seconds(c.beat)
            if int(c.value) >= 64:
                ch_downs.setdefault(ch, []).append(ev_s)
            else:
                ch_ups.setdefault(ch, []).append(ev_s)
        for vals in ch_downs.values():
            vals.sort()
        for vals in ch_ups.values():
            vals.sort()

    max_end_s = 0.0
    for n in notes:
        n_end_s = tl.beats_to_seconds(n.start_beat + n.duration_beats)
        ch = int(n.channel)
        downs = ch_downs.get(ch)
        if downs:
            downs_before = [d for d in downs if d <= n_end_s]
            if downs_before:
                ups = ch_ups.get(ch, [])
                ups_after = [u for u in ups if u > downs_before[-1]]
                if ups_after and ups_after[0] > n_end_s:
                    n_end_s = ups_after[0]
        max_end_s = max(max_end_s, n_end_s)
    return max_end_s


def resolve_render_timeline(
    notes: Sequence[NoteEvent],
    *,
    timeline: Timeline | None = None,
    duration_beats: float | None = None,
    duration_seconds: float | None = None,
    tail_seconds: float = 0.0,
    release_seconds: float = 0.0,
    cc_events: Sequence[CCEvent] | None = None,
) -> tuple[Timeline, int]:
    """Resolve ``(timeline, total_samples)`` from explicit duration arguments or note span."""
    tl = timeline or Timeline()
    if duration_seconds is not None:
        total_sec = float(duration_seconds) + float(tail_seconds)
    elif duration_beats is not None:
        total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
    elif notes:
        end_sec = max_sustain_end_seconds(notes, cc_events, tl)
        total_sec = end_sec + max(float(release_seconds), float(tail_seconds))
    else:
        return tl, 0
    return tl, tl.seconds_to_samples(total_sec)


def note_gate_samples(
    note: NoteEvent,
    tl: Timeline,
    *,
    min_samples: int = 1,
    cc_cache: ChannelMidiCache | None = None,
    total_samples: int | None = None,
) -> tuple[int, int]:
    """Return ``(start_sample, gate_samples)`` for ``note`` on ``tl`` (tempo-map & CC64 aware)."""
    start_beat = float(note.start_beat)
    start = max(0, int(tl.beats_to_samples(start_beat)))
    s_off = int(tl.beats_to_samples(start_beat + float(note.duration_beats)))
    if cc_cache is not None:
        s_downs, s_ups = cc_cache.sustain(int(note.channel))
        if s_downs:
            cap = total_samples if total_samples is not None else s_off
            s_off = extend_for_sustain(s_off, s_downs, s_ups, cap)
    gate = max(int(min_samples), s_off - start)
    return start, gate


def note_duration_seconds(
    note: NoteEvent,
    tl: Timeline,
    *,
    min_seconds: float = 0.0,
    cc_cache: ChannelMidiCache | None = None,
    total_samples: int | None = None,
) -> float:
    """Return tempo-map-aware duration in seconds for ``note`` on ``tl`` (with optional CC64 sustain)."""
    start_beat = float(note.start_beat)
    end_beat = start_beat + float(note.duration_beats)
    if cc_cache is not None:
        s_downs, s_ups = cc_cache.sustain(int(note.channel))
        if s_downs:
            start_s = max(0, int(tl.beats_to_samples(start_beat)))
            s_off = int(tl.beats_to_samples(end_beat))
            cap = total_samples if total_samples is not None else s_off
            s_off_ext = extend_for_sustain(s_off, s_downs, s_ups, cap)
            if s_off_ext > s_off:
                return max(
                    float(min_seconds), float(s_off_ext - start_s) / float(SAMPLE_RATE)
                )
    dur_s = float(tl.beats_to_seconds(end_beat)) - float(
        tl.beats_to_seconds(start_beat)
    )
    return max(float(min_seconds), dur_s)


class ChannelMidiCache:
    """Lazy per-channel cache for MIDI CC curves, CC64 sustain windows, and pitch bends."""

    def __init__(
        self,
        cc_events: Sequence[CCEvent] | None,
        pitch_bends: Sequence[PitchBendEvent] | None,
        tl: Timeline,
        total_samples: int,
        *,
        aftertouch_events: Sequence[AftertouchEvent] | None = None,
        polytouch_events: Sequence[PolyAftertouchEvent] | None = None,
    ) -> None:
        self._cc_events = cc_events
        self._pitch_bends = pitch_bends
        self._aftertouch_events = aftertouch_events
        self._polytouch_events = polytouch_events
        self._tl = tl
        self._total_samples = total_samples
        self._cc_cache: dict[tuple[int, int, int, bool], np.ndarray | None] = {}
        self._sustain_cache: dict[int, tuple[list[int], list[int]]] = {}
        self._pb_cache: dict[int, tuple[np.ndarray | None, float]] = {}
        self._at_cache: dict[int, np.ndarray | None] = {}
        self._poly_cache: dict[tuple[int, int], np.ndarray | None] = {}

    def cc_curve(
        self,
        channel: int,
        controller: int,
        default_val: int,
        *,
        hold_default_before_first: bool = False,
    ) -> np.ndarray | None:
        """Return a cached normalized CC curve for ``channel``, or ``None`` if no events exist."""
        if not self._cc_events:
            return None
        key = (channel, controller, default_val, hold_default_before_first)
        if key not in self._cc_cache:
            ch_ev = [
                c
                for c in self._cc_events
                if int(c.controller) == int(controller) and int(c.channel) == channel
            ]
            self._cc_cache[key] = (
                build_cc_curve(
                    ch_ev,
                    controller,
                    default_val,
                    self._tl,
                    self._total_samples,
                    hold_default_before_first=hold_default_before_first,
                )
                if ch_ev
                else None
            )
        return self._cc_cache[key]

    def cc1(self, channel: int) -> np.ndarray | None:
        """Return cached CC1 (Mod Wheel) curve for ``channel``, or ``None``."""
        return self.cc_curve(channel, 1, 0)

    def cc11(self, channel: int) -> np.ndarray | None:
        """Return cached CC11 (Expression) curve for ``channel``, or ``None``."""
        return self.cc_curve(channel, 11, 127)

    def cc74(self, channel: int) -> np.ndarray | None:
        """Return cached CC74 (Filter Cutoff) curve for ``channel``, or ``None``."""
        return self.cc_curve(channel, 74, 64, hold_default_before_first=True)

    def sustain(self, channel: int) -> tuple[list[int], list[int]]:
        """Return cached ``(sustain_downs, sustain_ups)`` sample indices for ``channel``."""
        if not self._cc_events:
            return [], []
        if channel not in self._sustain_cache:
            self._sustain_cache[channel] = extract_sustain_windows(
                self._cc_events, self._tl, channel=channel
            )
        return self._sustain_cache[channel]

    def pitch_bend(self, channel: int) -> tuple[np.ndarray | None, float]:
        """Return cached ``(pb_curve_or_none, min_ratio)`` for ``channel``."""
        if not self._pitch_bends:
            return None, 1.0
        if channel not in self._pb_cache:
            ch_pbs = [pb for pb in self._pitch_bends if int(pb.channel) == channel]
            if ch_pbs:
                curve = build_pitch_bend_curve(ch_pbs, self._tl, self._total_samples)
                if float(np.max(np.abs(curve))) > 1e-4:
                    min_ratio = float(2.0 ** (float(np.min(curve)) / 12.0))
                    self._pb_cache[channel] = (curve, min_ratio)
                else:
                    self._pb_cache[channel] = (None, 1.0)
            else:
                self._pb_cache[channel] = (None, 1.0)
        return self._pb_cache[channel]

    def aftertouch(self, channel: int) -> np.ndarray | None:
        """Return cached normalized ``[0.0, 1.0]`` channel aftertouch curve for ``channel``."""
        if not self._aftertouch_events:
            return None
        if channel not in self._at_cache:
            ch_ev = [
                e for e in self._aftertouch_events if int(e.channel) == int(channel)
            ]
            self._at_cache[channel] = (
                build_aftertouch_curve(ch_ev, self._tl, self._total_samples)
                if ch_ev
                else None
            )
        return self._at_cache[channel]

    def polytouch(self, channel: int, pitch: int) -> np.ndarray | None:
        """Return cached normalized ``[0.0, 1.0]`` polyphonic aftertouch curve for ``(channel, pitch)``."""
        if not self._polytouch_events:
            return None
        key = (int(channel), int(pitch))
        if key not in self._poly_cache:
            ev = [
                e
                for e in self._polytouch_events
                if int(e.channel) == key[0] and int(e.note) == key[1]
            ]
            self._poly_cache[key] = (
                build_polytouch_curve(ev, self._tl, self._total_samples) if ev else None
            )
        return self._poly_cache[key]

    def pressure_for_note(self, channel: int, pitch: int) -> np.ndarray | None:
        """Return effective pressure curve for ``(channel, pitch)`` with poly > channel precedence."""
        poly = self.polytouch(channel, pitch)
        if poly is not None:
            return poly
        return self.aftertouch(channel)


def build_aftertouch_curve(
    aftertouch_events: Sequence[AftertouchEvent] | None,
    tl: Timeline,
    total_samples: int,
    *,
    channel: int | None = None,
) -> np.ndarray:
    """Build a normalized ``[0.0, 1.0]`` sample-accurate channel aftertouch curve."""
    if total_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    if not aftertouch_events:
        return np.zeros(total_samples, dtype=np.float32)
    pts = sorted(
        [
            (tl.beats_to_samples(e.beat), float(np.clip(e.value, 0, 127)) / 127.0)
            for e in aftertouch_events
            if channel is None or int(e.channel) == int(channel)
        ],
        key=lambda x: x[0],
    )
    if not pts:
        return np.zeros(total_samples, dtype=np.float32)
    if pts[0][0] > 0:
        xs = np.array(
            [0, max(0, pts[0][0] - 1)] + [p[0] for p in pts] + [total_samples],
            dtype=np.float64,
        )
        ys = np.array([0.0, 0.0] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64)
    else:
        xs = np.array([0] + [p[0] for p in pts] + [total_samples], dtype=np.float64)
        ys = np.array(
            [pts[0][1]] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64
        )
    idx = np.arange(total_samples, dtype=np.float64)
    return np.interp(idx, xs, ys).astype(np.float32)


def build_polytouch_curve(
    polytouch_events: Sequence[PolyAftertouchEvent] | None,
    tl: Timeline,
    total_samples: int,
    *,
    channel: int | None = None,
    pitch: int | None = None,
) -> np.ndarray:
    """Build a normalized ``[0.0, 1.0]`` sample-accurate polyphonic aftertouch curve."""
    if total_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    if not polytouch_events:
        return np.zeros(total_samples, dtype=np.float32)
    pts = sorted(
        [
            (tl.beats_to_samples(e.beat), float(np.clip(e.value, 0, 127)) / 127.0)
            for e in polytouch_events
            if (channel is None or int(e.channel) == int(channel))
            and (pitch is None or int(e.note) == int(pitch))
        ],
        key=lambda x: x[0],
    )
    if not pts:
        return np.zeros(total_samples, dtype=np.float32)
    if pts[0][0] > 0:
        xs = np.array(
            [0, max(0, pts[0][0] - 1)] + [p[0] for p in pts] + [total_samples],
            dtype=np.float64,
        )
        ys = np.array([0.0, 0.0] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64)
    else:
        xs = np.array([0] + [p[0] for p in pts] + [total_samples], dtype=np.float64)
        ys = np.array(
            [pts[0][1]] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64
        )
    idx = np.arange(total_samples, dtype=np.float64)
    return np.interp(idx, xs, ys).astype(np.float32)


def build_pitch_bend_curve(
    pitch_bends: Sequence[PitchBendEvent] | None,
    tl: Timeline,
    total_samples: int,
    *,
    channel: int | None = None,
) -> np.ndarray:
    """Build a sample-accurate pitch-bend curve in semitones across ``total_samples``."""
    if total_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    if not pitch_bends:
        return np.zeros(total_samples, dtype=np.float32)

    pts = sorted(
        [
            (tl.beats_to_samples(pb.beat), float(pb.semitones))
            for pb in pitch_bends
            if channel is None or int(pb.channel) == int(channel)
        ],
        key=lambda x: x[0],
    )
    if not pts:
        return np.zeros(total_samples, dtype=np.float32)

    if pts[0][0] > 0:
        xs = np.array(
            [0, max(0, pts[0][0] - 1)] + [p[0] for p in pts] + [total_samples],
            dtype=np.float64,
        )
        ys = np.array([0.0, 0.0] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64)
    else:
        xs = np.array([0] + [p[0] for p in pts] + [total_samples], dtype=np.float64)
        ys = np.array(
            [pts[0][1]] + [p[1] for p in pts] + [pts[-1][1]], dtype=np.float64
        )
    idx = np.arange(total_samples, dtype=np.float64)
    return np.interp(idx, xs, ys).astype(np.float32)


def apply_pitch_bend_resample(
    stereo: np.ndarray,
    pb_semitones: np.ndarray,
    out_len: int,
) -> np.ndarray:
    """Thin wrapper delegating to shared ``vibewhl.core.dsp.apply_pitch_bend_resample``."""
    from vibewhl.core.dsp import apply_pitch_bend_resample as _shared_pb_resample

    return _shared_pb_resample(stereo, pb_semitones, out_len)


_BLOCK_SIZE_UNSET: Any = object()


def apply_block_lowpass(
    stereo: np.ndarray,
    cutoff_curve_hz: np.ndarray,
    resonance_q: float = 0.707,
    *,
    block_size: int | None = _BLOCK_SIZE_UNSET,
) -> np.ndarray:
    """Apply a static or per-sample time-varying 2-pole RBJ low-pass filter to ``(2, N)`` stereo audio.

    ``block_size`` is deprecated and ignored; modulated curves are filtered
    per-sample via time-varying DF-I biquad coefficients to prevent block-boundary zipper noise.
    """
    from scipy import signal

    if block_size is not _BLOCK_SIZE_UNSET:
        warnings.warn(
            "apply_block_lowpass() argument 'block_size' is deprecated and ignored "
            "(coefficients are evaluated per-sample); omit 'block_size'.",
            VibewhlDeprecationWarning,
            stacklevel=2,
        )
    n = stereo.shape[1]
    if n == 0 or cutoff_curve_hz.size == 0:
        return stereo
    fc_curve = np.asarray(cutoff_curve_hz, dtype=np.float64).reshape(-1)
    if fc_curve.size < n:
        fc_curve = np.pad(fc_curve, (0, n - fc_curve.size), mode="edge")
    elif fc_curve.size > n:
        fc_curve = fc_curve[:n]

    lo_fc = float(np.min(fc_curve))
    hi_fc = float(np.max(fc_curve))
    if hi_fc - lo_fc < 1.0:
        if lo_fc >= SAMPLE_RATE * 0.44 and resonance_q <= 0.75:
            return stereo
        sos = _rbj_lowpass_sos(lo_fc, resonance_q)
        return signal.sosfilt(sos, stereo, axis=1).astype(np.float32)

    from vibewhl.core.dsp import _rbj_section_coeffs, _timevarying_biquad_run

    fc_clipped = np.clip(fc_curve, 25.0, SAMPLE_RATE * 0.45)
    q_val = float(np.clip(resonance_q, 0.5, 14.0))
    b0, b1, b2, a1, a2 = _rbj_section_coeffs(fc_clipped, 0, q_val)
    coeffs = (
        b0[np.newaxis, :],
        b1[np.newaxis, :],
        b2[np.newaxis, :],
        a1[np.newaxis, :],
        a2[np.newaxis, :],
    )
    return _timevarying_biquad_run(stereo, coeffs).astype(np.float32)


class ExpressiveInstrumentMixin:
    """Shared pure-Python mixin providing tuning, pitch-bend, CC, and automation helpers."""

    def parameter_specs(self) -> dict[str, ParameterSpec]:
        return {}

    def parameter_defaults(self) -> dict[str, float]:
        """Return ``{param_name: default_value}`` derived from :meth:`parameter_specs`."""
        return {
            name: float(spec.default) for name, spec in self.parameter_specs().items()
        }

    def inspect(self) -> dict[str, Any]:
        """Return optional read-only structural metadata for session inspection."""
        return {}

    @staticmethod
    def _resolve_semitone_offset(
        pitch: int,
        reference_midi: int,
        fine_pitch_cents: float = 0.0,
        tuning: Any | None = None,
    ) -> float:
        """Compute exact semitone offset from ``reference_midi`` to ``pitch`` under ``tuning``."""
        if tuning is None and abs(float(fine_pitch_cents)) <= 1e-4:
            return float(pitch - reference_midi)
        target_hz = resolve_note_hz(pitch, fine_pitch_cents, tuning)
        return hz_to_semitone_offset(target_hz, reference_midi)

    @staticmethod
    def _build_cc_curve(
        cc_events: Sequence[CCEvent] | None,
        controller: int,
        default_val: int,
        tl: Timeline,
        total_samples: int,
        *,
        channel: int | None = None,
        hold_default_before_first: bool = False,
    ) -> np.ndarray:
        return build_cc_curve(
            cc_events,
            controller,
            default_val,
            tl,
            total_samples,
            channel=channel,
            hold_default_before_first=hold_default_before_first,
        )

    @staticmethod
    def _extract_sustain_windows(
        cc_events: Sequence[CCEvent] | None,
        tl: Timeline,
        *,
        channel: int | None = None,
    ) -> tuple[list[int], list[int]]:
        return extract_sustain_windows(cc_events, tl, channel=channel)

    @staticmethod
    def _extend_for_sustain(
        s_off: int,
        sustain_downs: Sequence[int],
        sustain_ups: Sequence[int],
        total_samples: int,
    ) -> int:
        return extend_for_sustain(s_off, sustain_downs, sustain_ups, total_samples)

    @staticmethod
    def _build_pitch_bend_curve(
        pitch_bends: Sequence[PitchBendEvent] | None,
        tl: Timeline,
        total_samples: int,
        *,
        channel: int | None = None,
    ) -> np.ndarray:
        return build_pitch_bend_curve(pitch_bends, tl, total_samples, channel=channel)

    @staticmethod
    def _apply_pitch_bend_resample(
        stereo: np.ndarray,
        pb_semitones: np.ndarray,
        out_len: int,
    ) -> np.ndarray:
        return apply_pitch_bend_resample(stereo, pb_semitones, out_len)

    @staticmethod
    def _build_expression_gain_curve(
        cc_events: Sequence[CCEvent] | None,
        tl: Timeline,
        total_samples: int,
        *,
        channel: int | None = None,
    ) -> np.ndarray | None:
        """Build combined CC11 (Expression) * CC7 (Channel Volume) gain curve for a channel."""
        if not cc_events or total_samples <= 0:
            return None
        scoped = [
            c for c in cc_events if channel is None or int(c.channel) == int(channel)
        ]
        if not scoped:
            return None
        gain: np.ndarray | None = None
        if any(int(c.controller) == 11 for c in scoped):
            gain = build_cc_curve(scoped, 11, 127, tl, total_samples)
        if any(int(c.controller) == 7 for c in scoped):
            cc7 = build_cc_curve(scoped, 7, 100, tl, total_samples)
            gain = cc7 if gain is None else (gain * cc7).astype(np.float32)
        return gain

    @staticmethod
    def _apply_expression_ccs(
        stereo: np.ndarray,
        cc_events: Sequence[CCEvent] | None,
        tl: Timeline,
        total_samples: int,
        *,
        channel: int | None = None,
    ) -> np.ndarray:
        """Apply MIDI CC11 (Expression) and CC7 (Channel Volume) smoothly to ``(2, N)`` audio."""
        gain = ExpressiveInstrumentMixin._build_expression_gain_curve(
            cc_events, tl, total_samples, channel=channel
        )
        if gain is None:
            return stereo
        return (stereo * gain[np.newaxis, :]).astype(np.float32, copy=False)

    @staticmethod
    def _evaluate_control_source(
        source: Any,
        tl: Timeline,
        total_samples: int,
        *,
        target: str,
    ) -> np.ndarray:
        """Evaluate an AutomationLane, Modulator, scalar, or ndarray to ``(total_samples,)`` float32."""
        if total_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        if isinstance(source, (int, float, np.number)):
            return np.full(total_samples, float(source), dtype=np.float32)
        if isinstance(source, np.ndarray):
            arr = np.asarray(source, dtype=np.float32).reshape(-1)
        else:
            from vibewhl.core.modulation import evaluate_modulator

            arr = np.asarray(
                evaluate_modulator(source, tl, total_samples, target=target),
                dtype=np.float32,
            ).reshape(-1)
        if arr.size == 0:
            return np.zeros(total_samples, dtype=np.float32)
        if arr.size < total_samples:
            arr = np.pad(arr, (0, total_samples - arr.size), mode="edge")
        return arr[:total_samples].astype(np.float32, copy=False)

    def _evaluate_param_automation(
        self,
        param_automation: Mapping[str, Any] | None,
        tl: Timeline,
        total_samples: int,
        *,
        aliases: Mapping[str, str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Validate and evaluate ``param_automation`` against ``self.parameter_specs()``."""
        if not param_automation:
            return {}
        specs = self.parameter_specs()
        lower_map = {k.lower(): k for k in specs}
        alias_map = {k.lower(): v for k, v in (aliases or {}).items()}
        resolved: dict[str, np.ndarray] = {}
        for raw_key, source in param_automation.items():
            key_str = str(raw_key).strip()
            low = key_str.lower()
            canon = specs.get(key_str)
            if canon is not None:
                canon_name = key_str
            elif low in lower_map:
                canon_name = lower_map[low]
            elif low in alias_map and alias_map[low] in specs:
                canon_name = alias_map[low]
            else:
                avail = ", ".join(sorted(specs)) or "(none)"
                raise ValueError(
                    f"{type(self).__name__} has no automatable parameter '{raw_key}'. "
                    f"Available: {avail}"
                )
            spec = specs[canon_name]
            arr = self._evaluate_control_source(
                source, tl, total_samples, target=canon_name
            )
            lo = -np.inf if spec.min_value is None else float(spec.min_value)
            hi = np.inf if spec.max_value is None else float(spec.max_value)
            if np.isfinite(lo) or np.isfinite(hi):
                arr = np.clip(arr, lo, hi).astype(np.float32)
            resolved[canon_name] = arr
        return resolved

    @staticmethod
    def _apply_block_lowpass(
        stereo: np.ndarray,
        cutoff_curve_hz: np.ndarray,
        resonance_q: float = 0.707,
    ) -> np.ndarray:
        return apply_block_lowpass(stereo, cutoff_curve_hz, resonance_q)

    def supported_note_expressions(self) -> frozenset[str]:
        """Return the set of per-note expression fields supported by this instrument."""
        return ALL_NOTE_EXPRESSIONS

    def render_capabilities(self) -> dict[str, bool]:
        """Declare which expressive render inputs this instrument honors.

        Unpitched percussion engines may override this to declare
        ``{"pitch_bends": False, "tuning": False}`` so ``render_instrument_notes()``
        emits a clear warning (or raises under ``strict_events=True``).
        """
        return {
            "cc_events": True,
            "pitch_bends": True,
            "param_automation": True,
            "tuning": True,
        }


ALL_NOTE_EXPRESSIONS: frozenset[str] = frozenset(
    {"expression", "slide", "porta", "mod_x", "mod_y"}
)


def note_active_expressions(note: NoteEvent) -> set[str]:
    """Return the active per-note expression field names on ``note``."""
    active: set[str] = set()
    expr = note.expression
    if expr is not None and (expr.pitch or expr.timbre or expr.pressure):
        active.add("expression")
    if note.slide:
        active.add("slide")
    if note.porta:
        active.add("porta")
    if abs(float(note.mod_x) - 0.5) > 1e-4:
        active.add("mod_x")
    if abs(float(note.mod_y) - 0.5) > 1e-4:
        active.add("mod_y")
    return active


def has_note_expression(note: NoteEvent) -> bool:
    """Return True if ``note`` has any non-default per-note expression field."""
    return bool(note_active_expressions(note))


def eval_note_expression_curve(
    points: Sequence[tuple[float, float]] | None,
    note_start_beat: float,
    start_idx: int,
    voice_len: int,
    tl: Timeline,
    *,
    clip_range: tuple[float, float] | None = None,
) -> np.ndarray | None:
    """Evaluate per-note ``(offset_beats, value)`` breakpoints into a sample-rate curve."""
    if not points or voice_len <= 0:
        return None
    pts = sorted(
        (
            float(tl.beats_to_samples(note_start_beat + float(off)) - start_idx),
            float(val),
        )
        for off, val in points
    )
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    sample_idx = np.arange(voice_len, dtype=np.float64)
    curve = np.interp(sample_idx, xs, ys, left=float(ys[0]), right=float(ys[-1]))
    if clip_range is not None:
        curve = np.clip(curve, clip_range[0], clip_range[1])
    return curve.astype(np.float32)


def build_note_glide_semitones(
    note: NoteEvent,
    prev_pitch: float | None,
    voice_len: int,
    *,
    slide_time_ms: float = 65.0,
    porta_time_ms: float = 95.0,
) -> np.ndarray | None:
    """Build a smooth per-sample semitone glide ramp from ``prev_pitch`` to ``note.pitch``."""
    if voice_len <= 0 or prev_pitch is None or not (note.slide or note.porta):
        return None
    delta = float(prev_pitch) - float(note.pitch)
    if abs(delta) <= 1e-4:
        return None
    glide_ms = porta_time_ms if note.porta else slide_time_ms
    glide_n = max(1, min(voice_len, round(glide_ms * 0.001 * SAMPLE_RATE)))
    curve = np.zeros(voice_len, dtype=np.float32)
    t = np.linspace(0.0, 1.0, glide_n, dtype=np.float64)
    # Smooth half-cosine ramp from delta -> 0
    curve[:glide_n] = (delta * 0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
    return curve


def build_note_expression_curves(
    note: NoteEvent,
    *,
    prev_pitch: float | None,
    start_idx: int,
    voice_len: int,
    tl: Timeline,
    slide_time_ms: float = 65.0,
    porta_time_ms: float = 95.0,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    float,
    float,
]:
    """Evaluate all per-note expression curves and X/Y offsets for a single voice.

    Returns ``(pitch_semis, timbre_curve, pressure_curve, mod_x_offset, mod_y_offset)``.
    Neutral defaults return ``(None, None, None, 0.0, 0.0)`` so callers can bypass DSP.
    """
    if voice_len <= 0 or not has_note_expression(note):
        return None, None, None, 0.0, 0.0

    expr = note.expression
    pitch_semis: np.ndarray | None = None
    if expr is not None and expr.pitch:
        cents = eval_note_expression_curve(
            expr.pitch, note.start_beat, start_idx, voice_len, tl
        )
        if cents is not None:
            pitch_semis = (cents / np.float32(100.0)).astype(np.float32)

    glide = build_note_glide_semitones(
        note,
        prev_pitch,
        voice_len,
        slide_time_ms=slide_time_ms,
        porta_time_ms=porta_time_ms,
    )
    if glide is not None:
        pitch_semis = glide if pitch_semis is None else (pitch_semis + glide)

    timbre_curve = (
        eval_note_expression_curve(
            expr.timbre,
            note.start_beat,
            start_idx,
            voice_len,
            tl,
            clip_range=(0.0, 1.0),
        )
        if expr is not None and expr.timbre
        else None
    )
    pressure_curve = (
        eval_note_expression_curve(
            expr.pressure,
            note.start_beat,
            start_idx,
            voice_len,
            tl,
            clip_range=(0.0, 1.0),
        )
        if expr is not None and expr.pressure
        else None
    )
    mod_x_offset = (
        float(note.mod_x) - 0.5 if abs(float(note.mod_x) - 0.5) > 1e-4 else 0.0
    )
    mod_y_offset = (
        float(note.mod_y) - 0.5 if abs(float(note.mod_y) - 0.5) > 1e-4 else 0.0
    )
    return pitch_semis, timbre_curve, pressure_curve, mod_x_offset, mod_y_offset


def apply_note_expression_post(
    voice: np.ndarray,
    *,
    pitch_semis: np.ndarray | None = None,
    timbre_curve: np.ndarray | None = None,
    pressure_curve: np.ndarray | None = None,
    mod_x_offset: float = 0.0,
    mod_y_offset: float = 0.0,
    base_cutoff_hz: float = 4500.0,
    resample_pitch: bool = True,
) -> np.ndarray:
    """Apply per-note pitch, timbre/mod_x/mod_y filtering, and pressure to a ``(2, N)`` voice.

    Bypasses all processing (returning ``voice`` unchanged) when all inputs are neutral.
    """
    n = voice.shape[1]
    if n <= 0:
        return voice

    has_pitch = (
        resample_pitch
        and pitch_semis is not None
        and pitch_semis.size > 0
        and float(np.max(np.abs(pitch_semis[:n]))) > 1e-4
    )
    has_filter = (
        timbre_curve is not None or abs(mod_x_offset) > 1e-4 or abs(mod_y_offset) > 1e-4
    )
    has_pressure = pressure_curve is not None

    if not (has_pitch or has_filter or has_pressure):
        return voice

    out = voice
    if has_pitch and pitch_semis is not None:
        out = apply_pitch_bend_resample(out, pitch_semis[:n], n)
        n = out.shape[1]
        if n <= 0:
            return out

    if has_filter:
        oct_shift = np.zeros(n, dtype=np.float32)
        if timbre_curve is not None:
            oct_shift += (timbre_curve[:n] - np.float32(0.5)) * np.float32(5.0)
        if abs(mod_x_offset) > 1e-4:
            oct_shift += np.float32(mod_x_offset * 6.0)
        if abs(mod_y_offset) > 1e-4:
            oct_shift += np.float32(mod_y_offset * 2.0)
        cutoff = np.clip(
            float(base_cutoff_hz) * np.power(2.0, oct_shift.astype(np.float64)),
            120.0,
            20000.0,
        ).astype(np.float32)
        eff_q = float(np.clip(0.707 * (2.0 ** (mod_y_offset * 3.0)), 0.5, 6.0))
        out = apply_block_lowpass(out, cutoff, resonance_q=eff_q)

    if has_pressure and pressure_curve is not None:
        gain = (0.25 + 0.75 * pressure_curve[:n]).astype(np.float32)
        out = (out * gain[np.newaxis, :]).astype(np.float32)

    return out
