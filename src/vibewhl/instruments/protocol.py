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

import math
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import (
    _SINC_HALF_WIDTH,
    _SINC_LUT_MAX,
    _SINC_OVERSAMPLE,
    _get_kaiser_sinc_lut,
    _rbj_lowpass_sos,
)
from vibewhl.core.params import ParameterSpec
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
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


class ChannelMidiCache:
    """Lazy per-channel cache for MIDI CC curves, CC64 sustain windows, and pitch bends."""

    def __init__(
        self,
        cc_events: Sequence[CCEvent] | None,
        pitch_bends: Sequence[PitchBendEvent] | None,
        tl: Timeline,
        total_samples: int,
    ) -> None:
        self._cc_events = cc_events
        self._pitch_bends = pitch_bends
        self._tl = tl
        self._total_samples = total_samples
        self._cc_cache: dict[tuple[int, int, int, bool], np.ndarray | None] = {}
        self._sustain_cache: dict[int, tuple[list[int], list[int]]] = {}
        self._pb_cache: dict[int, tuple[np.ndarray | None, float]] = {}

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
    """Resample ``stereo`` ``(2, M)`` using a time-varying pitch-bend curve in semitones.

    Uses ``soxr`` VHQ for constant pitch bends and a vectorized 32-tap Kaiser-windowed sinc
    lookup table with adaptive low-pass cutoff for time-varying pitch bends.
    """
    in_len = stereo.shape[1]
    if in_len < 2 or out_len <= 0:
        return stereo[:, : max(0, out_len)].copy()

    pb_raw = np.asarray(pb_semitones, dtype=np.float64).reshape(-1)
    if pb_raw.size == 0:
        pb = np.zeros(out_len, dtype=np.float64)
    elif pb_raw.size < out_len:
        pb = np.pad(pb_raw, (0, out_len - pb_raw.size), mode="edge")
    else:
        pb = pb_raw[:out_len]

    pb_min = float(np.min(pb))
    pb_max = float(np.max(pb))

    # Fast studio-grade path for constant pitch bend
    if (pb_max - pb_min) < 1e-4 and in_len >= 16:
        ratio = float(2.0 ** (pb_min / 12.0))
        if abs(ratio - 1.0) < 1e-6:
            return stereo[:, : min(in_len, out_len)].copy()
        import soxr

        src_rate = max(1.0, float(SAMPLE_RATE) * ratio)
        shifted = soxr.resample(
            np.ascontiguousarray(stereo.T, dtype=np.float32),
            src_rate,
            float(SAMPLE_RATE),
            quality="VHQ",
        )
        n_out = min(shifted.shape[0], out_len)
        return np.ascontiguousarray(shifted[:n_out].T, dtype=np.float32)

    ratios = np.power(2.0, pb / 12.0)
    pos = np.cumsum(ratios) - ratios[0]
    valid_mask = pos < (in_len - 1)
    if not np.any(valid_mask):
        return np.zeros((2, out_len), dtype=np.float32)
    n_valid = int(np.argmax(~valid_mask)) if not np.all(valid_mask) else out_len

    sinc_lut = _get_kaiser_sinc_lut()
    fc_scale = 0.90
    max_ratio = float(np.max(ratios[:n_valid]))
    min_fc = min(1.0, fc_scale / max(1.0, max_ratio))
    eff_half = math.ceil(_SINC_HALF_WIDTH / max(min_fc, 0.25))
    offsets = np.arange(-eff_half + 1, eff_half + 1, dtype=np.int64)

    padded = np.pad(
        stereo.astype(np.float64), ((0, 0), (eff_half, eff_half)), mode="edge"
    )
    out = np.zeros((2, n_valid), dtype=np.float32)

    block = 2048
    for start in range(0, n_valid, block):
        end = min(n_valid, start + block)
        p_blk = pos[start:end]
        r_blk = ratios[start:end]
        idx0 = np.floor(p_blk).astype(np.int64)
        # Scale low-pass cutoff inversely with upward pitch-bend ratio to suppress foldback
        fc = np.minimum(1.0, fc_scale / np.maximum(1.0, r_blk))[:, np.newaxis]
        tap_idx = idx0[:, np.newaxis] + offsets[np.newaxis, :] + eff_half
        dt = (
            np.abs(
                p_blk[:, np.newaxis] - (idx0[:, np.newaxis] + offsets[np.newaxis, :])
            )
            * fc
        )
        scaled = dt * float(_SINC_OVERSAMPLE)
        li = np.minimum(scaled.astype(np.int64), _SINC_LUT_MAX)
        lf = scaled - li
        in_range = scaled < _SINC_LUT_MAX
        weights = (
            np.where(
                in_range, sinc_lut[li] + lf * (sinc_lut[li + 1] - sinc_lut[li]), 0.0
            )
            * fc
        )
        w_sum = np.sum(weights, axis=1, keepdims=True)
        weights = np.where(np.abs(w_sum) > 1e-12, weights / w_sum, weights)

        out[0, start:end] = np.sum(padded[0, tap_idx] * weights, axis=1).astype(
            np.float32
        )
        out[1, start:end] = np.sum(padded[1, tap_idx] * weights, axis=1).astype(
            np.float32
        )

    return out


def apply_block_lowpass(
    stereo: np.ndarray,
    cutoff_curve_hz: np.ndarray,
    resonance_q: float = 0.707,
    *,
    block_size: int = 128,
) -> np.ndarray:
    """Apply a static or per-sample time-varying 2-pole RBJ low-pass filter to ``(2, N)`` stereo audio.

    ``block_size`` is retained for backward compatibility; modulated curves are filtered
    per-sample via time-varying DF-I biquad coefficients to prevent block-boundary zipper noise.
    """
    from scipy import signal

    _ = block_size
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
