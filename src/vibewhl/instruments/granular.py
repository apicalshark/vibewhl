"""Polyphonic Granular Synthesizer instrument.

Supports deterministic overlap-add granular synthesis from any ``AudioBuffer``,
audio file path, or bundled sample key with configurable grain size, density,
scan position, position spray, pitch jitter, window shapes (``hann``, ``tukey``,
``gaussian``), stereo spread, multi-mode biquad filter, ADSR envelope,
``cc_events``, ``pitch_bends``, ``param_automation``, and microtonal ``tuning``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soxr
from scipy.signal.windows import gaussian, tukey

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.fx.oversample import oversampled_process
from vibewhl.instruments._tuning import hz_to_semitone_offset, resolve_note_hz
from vibewhl.instruments.sampler import (
    _adsr_envelope,
    _resolve_audio_source,
    _sustain_pedal_lookup,
    _sustained_end,
)
from vibewhl.instruments.sfz import (
    _SINC_HALF_WIDTH,
    _SINC_LUT,
    _SINC_LUT_MAX,
    _SINC_OVERSAMPLE,
    _apply_sfz_filter,
    _build_cc_curve,
    _build_pitch_bend_curve,
)

WindowType = Literal["hann", "tukey", "gaussian"]
_OLA_WEIGHT_FLOOR: float = 0.01
_SINC_FC_SCALE: float = 0.85
_SINC_BLOCK_SIZE: int = 2048


def _pitch_resample_padded(stereo: np.ndarray, semitones: float) -> np.ndarray:
    """Resample `(2, N)` stereo audio by `semitones` using odd-reflection-padded `soxr` VHQ."""
    in_len = stereo.shape[1]
    if abs(semitones) < 1e-4 or in_len < 2:
        return stereo
    ratio = float(2.0 ** (semitones / 12.0))
    pad = min(1024, in_len - 1)
    work = (
        np.pad(stereo, ((0, 0), (pad, pad)), mode="reflect", reflect_type="odd")
        if pad > 0
        else stereo
    )
    src_rate = max(1.0, float(SAMPLE_RATE) * ratio)
    pitched_fc = soxr.resample(
        np.ascontiguousarray(work.T, dtype=np.float32),
        src_rate,
        float(SAMPLE_RATE),
        quality="VHQ",
    )
    pitched_full = pitched_fc.T
    pad_out = round(pad / ratio)
    expected_len = max(2, round(in_len / ratio))
    if pitched_full.shape[1] < 2:
        return np.pad(
            np.ascontiguousarray(pitched_full, dtype=np.float32),
            ((0, 0), (0, max(0, 2 - pitched_full.shape[1]))),
            mode="edge",
        )
    start = min(pad_out, max(0, pitched_full.shape[1] - 2))
    end = min(pitched_full.shape[1], start + expected_len)
    out = np.ascontiguousarray(pitched_full[:, start:end], dtype=np.float32)
    if out.shape[1] < 2:
        out = np.pad(out, ((0, 0), (0, 2 - out.shape[1])), mode="edge")
    return out


def _sinc_resample_grain(
    src_f64: np.ndarray,
    read_pos: np.ndarray,
    pitch_ratio: float,
) -> np.ndarray:
    """Resample `(2, M)` float64 source at `read_pos` using the 32-tap Kaiser-windowed sinc LUT."""
    src_len = src_f64.shape[1]
    n_out = read_pos.size
    if src_len < 2 or n_out <= 0:
        return np.zeros((2, max(0, n_out)), dtype=np.float32)

    fc = min(1.0, _SINC_FC_SCALE / max(1.0, pitch_ratio))
    eff_half = math.ceil(_SINC_HALF_WIDTH / max(fc, 0.25))
    offsets = np.arange(-eff_half + 1, eff_half + 1, dtype=np.int64)

    min_idx = math.floor(float(read_pos[0])) - eff_half + 1
    max_idx = math.floor(float(read_pos[-1])) + eff_half
    pad_left = max(0, -min_idx)
    pad_right = max(0, max_idx - (src_len - 1))
    slice_start = max(0, min_idx)
    slice_end = min(src_len, max_idx + 1)
    seg = src_f64[:, slice_start:slice_end]
    if pad_left > 0 or pad_right > 0:
        if seg.shape[1] > max(pad_left, pad_right):
            seg = np.pad(seg, ((0, 0), (pad_left, pad_right)), mode="reflect", reflect_type="odd")
        else:
            seg = np.pad(seg, ((0, 0), (pad_left, pad_right)), mode="edge")

    base_offset = slice_start - pad_left
    out = np.zeros((2, n_out), dtype=np.float32)

    for start in range(0, n_out, _SINC_BLOCK_SIZE):
        end = min(n_out, start + _SINC_BLOCK_SIZE)
        p_blk = read_pos[start:end]
        idx0 = np.floor(p_blk).astype(np.int64)
        tap_idx = idx0[:, np.newaxis] + offsets[np.newaxis, :] - base_offset
        dt = np.abs(p_blk[:, np.newaxis] - (idx0[:, np.newaxis] + offsets[np.newaxis, :])) * fc
        scaled = dt * float(_SINC_OVERSAMPLE)
        li = np.minimum(scaled.astype(np.int64), _SINC_LUT_MAX)
        lf = scaled - li
        in_range = scaled < _SINC_LUT_MAX
        weights = (
            np.where(in_range, _SINC_LUT[li] + lf * (_SINC_LUT[li + 1] - _SINC_LUT[li]), 0.0) * fc
        )
        w_sum = np.sum(weights, axis=1, keepdims=True)
        weights = np.where(np.abs(w_sum) > 1e-12, weights / w_sum, weights)

        out[0, start:end] = np.sum(seg[0, tap_idx] * weights, axis=1).astype(np.float32)
        out[1, start:end] = np.sum(seg[1, tap_idx] * weights, axis=1).astype(np.float32)

    return out


def _soft_knee_ceiling(arr: np.ndarray) -> np.ndarray:
    """Apply smooth tanh soft-knee limiting above 0.8 magnitude."""
    mag = np.abs(arr)
    over = mag > 0.8
    if not np.any(over):
        return arr
    res = arr.copy()
    res[over] = np.sign(arr[over]) * (0.8 + 0.2 * np.tanh((mag[over] - 0.8) / 0.2))
    return res


def _make_grain_window(length: int, window_type: WindowType) -> np.ndarray:
    """Return a float32 grain window of `length` samples."""
    n = max(2, int(length))
    wt = window_type.lower()
    if wt == "hann":
        win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float64) / float(n))
    elif wt == "tukey":
        win = tukey(n, alpha=0.5, sym=False)
    elif wt == "gaussian":
        std = max(1.0, 0.2 * n)
        win = gaussian(n, std=std, sym=False)
        # Ensure endpoints taper cleanly to zero
        win = win - float(min(win[0], win[-1]))
        peak = float(np.max(win))
        if peak > 1e-8:
            win = win / peak
    else:
        raise ValueError(
            f"Unsupported granular window '{window_type}'. Expected 'hann', 'tukey', or 'gaussian'."
        )
    return win.astype(np.float32)


def _eval_automation_curve(
    src: Any,
    tl: Timeline,
    total_samples: int,
    target: str,
) -> np.ndarray | None:
    """Evaluate a modulator / AutomationLane / ndarray into a `(total_samples,)` float32 curve."""
    if src is None:
        return None
    if isinstance(src, np.ndarray):
        arr = np.asarray(src, dtype=np.float32).reshape(-1)
    elif isinstance(src, (int, float)):
        return np.full(total_samples, float(src), dtype=np.float32)
    else:
        from vibewhl.core.modulation import evaluate_modulator

        arr = np.asarray(
            evaluate_modulator(src, tl, total_samples, target=target),
            dtype=np.float32,
        ).reshape(-1)
    if arr.size == 0:
        return np.zeros(total_samples, dtype=np.float32)
    if arr.size < total_samples:
        arr = np.pad(arr, (0, total_samples - arr.size), mode="edge")
    return arr[:total_samples]


class GranularSynth:
    """Playable polyphonic granular synthesizer driven by any AudioBuffer or sample source."""

    def __init__(
        self,
        source: str | Path | AudioBuffer,
        *,
        root_note: int = 60,
        grain_ms: float = 65.0,
        density: float = 18.0,
        position: float = 0.0,
        scan_rate: float = 0.0,
        spray: float = 0.0,
        pitch_jitter: float = 0.0,
        window: WindowType = "hann",
        stereo_spread: float = 0.0,
        filter_type: str = "lpf_2p",
        cutoff_hz: float | None = None,
        resonance_db: float = 0.0,
        attack_s: float = 0.02,
        decay_s: float = 0.15,
        sustain: float = 0.85,
        release_s: float = 0.25,
        seed: int = 42,
    ) -> None:
        wt = str(window).lower()
        if wt not in ("hann", "tukey", "gaussian"):
            raise ValueError(
                f"Unsupported granular window '{window}'. Expected 'hann', 'tukey', or 'gaussian'."
            )
        self.buffer: AudioBuffer = _resolve_audio_source(source)
        self.root_note: int = int(root_note)
        self.grain_ms: float = max(2.0, float(grain_ms))
        self.density: float = max(0.5, float(density))
        self.position: float = float(np.clip(position, 0.0, 1.0))
        self.scan_rate: float = float(scan_rate)
        self.spray: float = float(np.clip(spray, 0.0, 1.0))
        self.pitch_jitter: float = max(0.0, float(pitch_jitter))
        self.window: WindowType = wt  # type: ignore[assignment]
        self.stereo_spread: float = float(np.clip(stereo_spread, 0.0, 1.0))
        self.filter_type: str = str(filter_type).lower()
        self.cutoff_hz: float | None = float(cutoff_hz) if cutoff_hz is not None else None
        self.resonance_db: float = max(0.0, float(resonance_db))
        self.attack_s: float = max(0.001, float(attack_s))
        self.decay_s: float = max(0.0, float(decay_s))
        self.sustain: float = float(np.clip(sustain, 0.0, 1.0))
        self.release_s: float = max(0.005, float(release_s))
        self.seed: int = int(seed)

    def _render_voice(
        self,
        *,
        base_semis: float,
        note_n: int,
        voice_n: int,
        start_idx: int,
        rng: np.random.Generator,
        pos_curve: np.ndarray | None,
        grain_ms_curve: np.ndarray | None,
        density_curve: np.ndarray | None,
        spray_curve: np.ndarray | None,
        spread_curve: np.ndarray | None,
        pb_curve: np.ndarray | None,
        cutoff_curve: np.ndarray | None,
        cc74_curve: np.ndarray | None,
    ) -> np.ndarray:
        src = self.buffer.data
        src_len = src.shape[1]
        if src_len < 2 or voice_n <= 0:
            return np.zeros((2, max(0, voice_n)), dtype=np.float32)

        voice = np.zeros((2, voice_n), dtype=np.float64)
        w_sum = np.zeros(voice_n, dtype=np.float64)
        window_cache: dict[int, np.ndarray] = {}

        # Use studio-grade soxr VHQ resampling once per voice when pitch is constant;
        # fall back to per-grain 32-tap Kaiser-windowed sinc LUT for varying pitch.
        pb_is_constant = True
        const_pb_semis = 0.0
        if pb_curve is not None and pb_curve.size > 0:
            pb_min = float(np.min(pb_curve))
            pb_max = float(np.max(pb_curve))
            if (pb_max - pb_min) < 1e-4:
                const_pb_semis = pb_min
            else:
                pb_is_constant = False

        use_constant_pitch = self.pitch_jitter <= 1e-6 and pb_is_constant
        pitched_src: np.ndarray | None = (
            _pitch_resample_padded(src, base_semis + const_pb_semis)
            if use_constant_pitch
            else None
        )
        src_f64: np.ndarray | None = None if use_constant_pitch else src.astype(np.float64)

        t_pos = 0.0
        while t_pos < voice_n:
            idx_local = min(int(t_pos), voice_n - 1)
            idx_global = start_idx + idx_local

            cur_grain_ms = (
                max(2.0, float(grain_ms_curve[idx_local]))
                if grain_ms_curve is not None
                else self.grain_ms
            )
            cur_density = (
                max(0.5, float(density_curve[idx_local]))
                if density_curve is not None
                else self.density
            )
            cur_spray = (
                float(np.clip(spray_curve[idx_local], 0.0, 1.0))
                if spray_curve is not None
                else self.spray
            )
            cur_spread = (
                float(np.clip(spread_curve[idx_local], 0.0, 1.0))
                if spread_curve is not None
                else self.stereo_spread
            )

            # Determine scan position in [0, 1]
            if pos_curve is not None:
                base_pos = float(pos_curve[idx_local])
            else:
                elapsed_s = idx_local / float(SAMPLE_RATE)
                base_pos = self.position + self.scan_rate * elapsed_s
            if cur_spray > 1e-6:
                base_pos += float(rng.uniform(-cur_spray, cur_spray))
            norm_pos = float(np.clip(base_pos, 0.0, 1.0))

            grain_out_len = max(8, round(cur_grain_ms * 0.001 * SAMPLE_RATE))

            if pitched_src is not None:
                pitched_len = pitched_src.shape[1]
                eff_len = min(grain_out_len, pitched_len)
                is_truncated = eff_len < grain_out_len
                if eff_len not in window_cache:
                    window_cache[eff_len] = _make_grain_window(eff_len, self.window)
                win = window_cache[eff_len]

                max_p_start = max(0, pitched_len - eff_len)
                p_start = min(max_p_start, round(norm_pos * max_p_start))
                g_l = pitched_src[0, p_start : p_start + eff_len] * win
                g_r = pitched_src[1, p_start : p_start + eff_len] * win
            else:
                # Pitch ratio for this grain (varying via pitch_jitter or pb_curve)
                grain_semis = base_semis
                if pb_curve is not None:
                    grain_semis += float(pb_curve[idx_local])
                if self.pitch_jitter > 1e-6:
                    grain_semis += float(rng.uniform(-self.pitch_jitter, self.pitch_jitter))
                pitch_ratio = float(2.0 ** (grain_semis / 12.0))

                avail_out_len = max(2, math.floor((src_len - 1) / pitch_ratio) + 1)
                eff_len = min(grain_out_len, avail_out_len)
                is_truncated = eff_len < grain_out_len
                if eff_len not in window_cache:
                    window_cache[eff_len] = _make_grain_window(eff_len, self.window)
                win = window_cache[eff_len]

                src_span = max(0.0, (eff_len - 1) * pitch_ratio)
                max_src_start = max(0.0, float(src_len - 1) - src_span)
                src_start = norm_pos * max_src_start
                read_pos = src_start + np.arange(eff_len, dtype=np.float64) * pitch_ratio

                assert src_f64 is not None
                grain = _sinc_resample_grain(src_f64, read_pos, pitch_ratio)
                g_l = grain[0] * win
                g_r = grain[1] * win

            # Per-grain stereo spread pan
            if cur_spread > 1e-4:
                pan = float(rng.uniform(-cur_spread, cur_spread))
                angle = (pan + 1.0) * (np.pi / 4.0)
                gl_gain = float(np.cos(angle)) * math.sqrt(2.0)
                gr_gain = float(np.sin(angle)) * math.sqrt(2.0)
                g_l = g_l * gl_gain
                g_r = g_r * gr_gain

            out_start = idx_local
            out_end = min(voice_n, out_start + eff_len)
            take = out_end - out_start
            if take > 0:
                voice[0, out_start:out_end] += g_l[:take]
                voice[1, out_start:out_end] += g_r[:take]
                if is_truncated:
                    w_sum[out_start:out_end] += 1.0
                else:
                    w_sum[out_start:out_end] += win[:take]

            # Advance to next grain onset (with slight deterministic jitter when spray > 0)
            hop = float(SAMPLE_RATE) / cur_density
            if cur_spray > 1e-6:
                hop *= float(rng.uniform(1.0 - 0.15 * cur_spray, 1.0 + 0.15 * cur_spray))
            t_pos += max(4.0, hop)
            _ = idx_global  # keep reference clear

        # Per-sample OLA window-sum normalization with smooth floor threshold
        norm = np.sqrt(w_sum * w_sum + _OLA_WEIGHT_FLOOR * _OLA_WEIGHT_FLOOR)
        voice_f32 = (voice / norm[np.newaxis, :]).astype(np.float32)

        # Apply ADSR amplitude envelope
        env = _adsr_envelope(
            voice_n,
            note_n,
            self.attack_s,
            self.decay_s,
            self.sustain,
            self.release_s,
        )
        voice_f32 *= env[np.newaxis, :]

        # Apply optional multi-mode filter (static, automated, or CC74-modulated)
        has_cutoff_auto = cutoff_curve is not None
        has_cc74 = cc74_curve is not None
        if self.cutoff_hz is not None or has_cutoff_auto or has_cc74:
            if has_cutoff_auto and cutoff_curve is not None:
                fc_curve = cutoff_curve.astype(np.float64).copy()
            else:
                base_fc = self.cutoff_hz if self.cutoff_hz is not None else 18000.0
                fc_curve = np.full(voice_n, base_fc, dtype=np.float64)
            if has_cc74 and cc74_curve is not None:
                # Map CC74 (0..1, centered at 0.5) to ±2 octaves
                fc_curve = fc_curve * np.power(2.0, (cc74_curve.astype(np.float64) - 0.5) * 4.0)
            fc_curve = np.clip(fc_curve, 25.0, SAMPLE_RATE * 0.45)
            voice_f32 = _apply_sfz_filter(
                voice_f32,
                fil_type=self.filter_type,
                cutoff_hz=float(fc_curve[0]),
                resonance_db=self.resonance_db,
                cutoff_curve_hz=fc_curve,
            )

        return voice_f32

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
        param_automation: Mapping[str, Any] | None = None,
        tuning: Any | None = None,
        seed: int | None = None,
    ) -> AudioBuffer:
        """Render polyphonic granular synthesis for `notes` to a canonical stereo AudioBuffer."""
        tl = timeline or Timeline()
        if duration_seconds is not None:
            total_sec = float(duration_seconds) + float(tail_seconds)
        elif duration_beats is not None:
            total_sec = tl.beats_to_seconds(duration_beats) + float(tail_seconds)
        elif notes:
            end_beat = max(n.start_beat + n.duration_beats for n in notes)
            total_sec = tl.beats_to_seconds(end_beat) + max(self.release_s, float(tail_seconds))
        else:
            return AudioBuffer.silence(0)

        total_samples = tl.seconds_to_samples(total_sec)
        if total_samples <= 0 or self.buffer.num_samples < 2:
            return AudioBuffer.silence(max(0, total_samples))

        auto = param_automation or {}
        pos_src = auto.get("position", auto.get("scan_position"))
        grain_ms_src = auto.get("grain_ms")
        density_src = auto.get("density")
        spray_src = auto.get("spray")
        spread_src = auto.get("stereo_spread")
        cutoff_src = auto.get("cutoff_hz", auto.get("cutoff"))

        pos_full = _eval_automation_curve(pos_src, tl, total_samples, "position")
        grain_ms_full = _eval_automation_curve(grain_ms_src, tl, total_samples, "grain_ms")
        density_full = _eval_automation_curve(density_src, tl, total_samples, "density")
        spray_full = _eval_automation_curve(spray_src, tl, total_samples, "spray")
        spread_full = _eval_automation_curve(spread_src, tl, total_samples, "stereo_spread")
        cutoff_full = _eval_automation_curve(cutoff_src, tl, total_samples, "cutoff_hz")

        # Per-channel CC1, CC11, CC74, CC64, and pitch-bend caches
        cc1_by_channel: dict[int, np.ndarray | None] = {}
        cc11_by_channel: dict[int, np.ndarray | None] = {}
        cc74_by_channel: dict[int, np.ndarray | None] = {}
        sustain_by_channel: dict[int, tuple[list[int], list[int]]] = {}
        pb_by_channel: dict[int, np.ndarray | None] = {}

        def _get_cc1(channel: int) -> np.ndarray | None:
            if not cc_events:
                return None
            if channel not in cc1_by_channel:
                ch_ev = [c for c in cc_events if c.controller == 1 and int(c.channel) == channel]
                cc1_by_channel[channel] = (
                    _build_cc_curve(ch_ev, 1, 0, tl, total_samples) if ch_ev else None
                )
            return cc1_by_channel[channel]

        def _get_cc11(channel: int) -> np.ndarray | None:
            if not cc_events:
                return None
            if channel not in cc11_by_channel:
                ch_ev = [c for c in cc_events if c.controller == 11 and int(c.channel) == channel]
                cc11_by_channel[channel] = (
                    _build_cc_curve(ch_ev, 11, 127, tl, total_samples) if ch_ev else None
                )
            return cc11_by_channel[channel]

        def _get_cc74(channel: int) -> np.ndarray | None:
            if not cc_events:
                return None
            if channel not in cc74_by_channel:
                ch_ev = [c for c in cc_events if c.controller == 74 and int(c.channel) == channel]
                cc74_by_channel[channel] = (
                    _build_cc_curve(ch_ev, 74, 64, tl, total_samples, hold_default_before_first=True)
                    if ch_ev
                    else None
                )
            return cc74_by_channel[channel]

        def _get_sustain(channel: int) -> tuple[list[int], list[int]]:
            if not cc_events:
                return [], []
            if channel not in sustain_by_channel:
                sustain_by_channel[channel] = _sustain_pedal_lookup(
                    cc_events, tl, total_samples, channel=channel
                )
            return sustain_by_channel[channel]

        def _get_pb(channel: int) -> np.ndarray | None:
            if not pitch_bends:
                return None
            if channel not in pb_by_channel:
                ch_pbs = [pb for pb in pitch_bends if int(pb.channel) == channel]
                if ch_pbs:
                    curve = _build_pitch_bend_curve(ch_pbs, tl, total_samples)
                    pb_by_channel[channel] = curve if float(np.max(np.abs(curve))) > 1e-4 else None
                else:
                    pb_by_channel[channel] = None
            return pb_by_channel[channel]

        render_seed = self.seed if seed is None else int(seed)
        rng = np.random.default_rng(render_seed)
        out = np.zeros((2, total_samples), dtype=np.float32)
        rel_n = round(self.release_s * SAMPLE_RATE)

        for note in sorted(notes, key=lambda n: (n.start_beat, n.pitch)):
            start_idx = tl.beats_to_samples(note.start_beat)
            if start_idx >= total_samples:
                continue
            ch = int(note.channel)
            end_idx = tl.beats_to_samples(note.start_beat + note.duration_beats)
            sustain_downs, sustain_ups = _get_sustain(ch)
            end_idx = _sustained_end(end_idx, sustain_downs, sustain_ups, total_samples)
            note_n = max(1, end_idx - start_idx)
            voice_n = min(note_n + rel_n, total_samples - start_idx)
            if voice_n <= 0:
                continue

            if tuning is not None or abs(note.fine_pitch_cents) > 1e-4:
                target_hz = resolve_note_hz(note.pitch, note.fine_pitch_cents, tuning)
                base_semis = hz_to_semitone_offset(target_hz, self.root_note)
            else:
                base_semis = float(note.pitch - self.root_note)

            # CC1 modulates scan position per channel when no explicit position automation is given
            eff_pos_full = pos_full if pos_full is not None else _get_cc1(ch)
            cc74_full = _get_cc74(ch)
            cc11_full = _get_cc11(ch)
            pb_ch = _get_pb(ch)

            voice = self._render_voice(
                base_semis=base_semis,
                note_n=note_n,
                voice_n=voice_n,
                start_idx=start_idx,
                rng=rng,
                pos_curve=eff_pos_full[start_idx : start_idx + voice_n] if eff_pos_full is not None else None,
                grain_ms_curve=(
                    grain_ms_full[start_idx : start_idx + voice_n] if grain_ms_full is not None else None
                ),
                density_curve=(
                    density_full[start_idx : start_idx + voice_n] if density_full is not None else None
                ),
                spray_curve=(
                    spray_full[start_idx : start_idx + voice_n] if spray_full is not None else None
                ),
                spread_curve=(
                    spread_full[start_idx : start_idx + voice_n] if spread_full is not None else None
                ),
                pb_curve=pb_ch[start_idx : start_idx + voice_n] if pb_ch is not None else None,
                cutoff_curve=(
                    cutoff_full[start_idx : start_idx + voice_n] if cutoff_full is not None else None
                ),
                cc74_curve=(
                    cc74_full[start_idx : start_idx + voice_n] if cc74_full is not None else None
                ),
            )

            vel_gain = float(np.clip(note.velocity, 1, 127)) / 127.0
            voice *= vel_gain
            if cc11_full is not None:
                voice *= cc11_full[start_idx : start_idx + voice_n][np.newaxis, :]
            if abs(note.pan) > 1e-3:
                p_norm = float(np.clip(note.pan, -1.0, 1.0))
                angle = (p_norm + 1.0) * (np.pi / 4.0)
                voice[0] *= float(np.cos(angle)) * math.sqrt(2.0)
                voice[1] *= float(np.sin(angle)) * math.sqrt(2.0)

            out[:, start_idx : start_idx + voice_n] += voice

        # 4x oversampled soft-knee ceiling for dense polyphonic grain clouds
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.8:
            out = oversampled_process(out, _soft_knee_ceiling, oversample=4).astype(np.float32)
            post_peak = float(np.max(np.abs(out)))
            if post_peak > 1.0:
                out *= np.float32(1.0 / post_peak)

        return AudioBuffer(out.astype(np.float32))
