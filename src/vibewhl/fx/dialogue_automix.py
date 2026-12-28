"""Multitrack Dugan-style gain-sharing and loudness-balanced dialogue automixer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import (
    ParameterValidationError,
    validate_finite_float,
)
from vibewhl.core.timeline import Timeline


@dataclass
class DialogueAutomixResult:
    """Output of :func:`dialogue_automix`."""

    tracks: dict[str, AudioBuffer]
    mix: AudioBuffer
    gain_lanes: dict[str, AutomationLane] = field(default_factory=dict)
    pre_level_db: dict[str, float] = field(default_factory=dict)
    mean_attenuation_db: dict[str, float] = field(default_factory=dict)


def _pad_to_length(buf: AudioBuffer, target_samples: int) -> np.ndarray:
    data = buf.data.astype(np.float32, copy=False)
    if data.shape[1] == target_samples:
        return data
    out = np.zeros((2, target_samples), dtype=np.float32)
    out[:, : data.shape[1]] = data
    return out


def _smooth_gain_db_asymmetric(
    gain_db: np.ndarray,
    *,
    hop_sec: float,
    attack_ms: float,
    release_ms: float,
) -> np.ndarray:
    """One-pole asymmetric smoother in dB (faster opening/attack, smoother closing/release)."""
    n = int(gain_db.size)
    if n <= 1:
        return gain_db.copy()
    att_s = max(1e-4, attack_ms / 1000.0)
    rel_s = max(1e-4, release_ms / 1000.0)
    a_att = float(np.exp(-hop_sec / att_s))
    a_rel = float(np.exp(-hop_sec / rel_s))
    out = np.empty(n, dtype=np.float64)
    cur = float(gain_db[0])
    out[0] = cur
    for i in range(1, n):
        tgt = float(gain_db[i])
        # Opening (gain increasing toward 0 dB) uses attack; ducking (gain decreasing) uses release
        coeff = a_att if tgt > cur else a_rel
        cur = coeff * cur + (1.0 - coeff) * tgt
        out[i] = cur
    return out


def dialogue_automix(
    tracks: Mapping[str, AudioBuffer],
    *,
    target_rms_db: float = -20.0,
    level_match: bool = True,
    max_boost_db: float = 12.0,
    max_cut_db: float = 12.0,
    max_attenuation_db: float = 18.0,
    strength: float = 1.0,
    attack_ms: float = 15.0,
    release_ms: float = 180.0,
    silence_threshold_db: float = -50.0,
    weights: Mapping[str, float] | None = None,
    hop_ms: float = 10.0,
    timeline: Timeline | None = None,
) -> DialogueAutomixResult:
    """Level and Dugan-style gain-share multiple dialogue tracks without pumping.

    1. Optionally pre-levels each speaker's active speech RMS to ``target_rms_db``
       (clamped within ``[-max_cut_db, +max_boost_db]``).
    2. Computes per-frame RMS envelopes across all channels and applies Dugan-style
       gain-sharing ``g_i(t) = (w_i * rms_i(t)) / sum_j(w_j * rms_j(t))`` so active
       speakers stay near 0 dB while inactive mics smoothly duck by up to
       ``max_attenuation_db`` without noise-floor pumping.
    """
    if not isinstance(tracks, Mapping) or not tracks:
        raise ParameterValidationError(
            "tracks must be a non-empty mapping of track name to AudioBuffer.",
            parameter="tracks",
        )
    target_db = validate_finite_float(
        "target_rms_db", target_rms_db, min_value=-60.0, max_value=-1.0
    )
    max_boost = validate_finite_float(
        "max_boost_db", max_boost_db, min_value=0.0, max_value=36.0
    )
    max_cut = validate_finite_float(
        "max_cut_db", max_cut_db, min_value=0.0, max_value=36.0
    )
    max_atten = validate_finite_float(
        "max_attenuation_db", max_attenuation_db, min_value=0.0, max_value=60.0
    )
    strength_v = validate_finite_float(
        "strength", strength, min_value=0.0, max_value=2.0
    )
    att_ms = validate_finite_float(
        "attack_ms", attack_ms, min_value=1.0, max_value=1000.0
    )
    rel_ms = validate_finite_float(
        "release_ms", release_ms, min_value=5.0, max_value=5000.0
    )
    sil_db = validate_finite_float(
        "silence_threshold_db", silence_threshold_db, min_value=-100.0, max_value=0.0
    )
    hop_v = validate_finite_float("hop_ms", hop_ms, min_value=2.0, max_value=100.0)

    names = list(tracks.keys())
    validated: dict[str, AudioBuffer] = {}
    for name in names:
        validated[name] = validate_audio_buffer(
            tracks[name], parameter=f"tracks[{name!r}]"
        )

    chan_weights: dict[str, float] = {}
    for name in names:
        w = float(weights.get(name, 1.0)) if weights is not None else 1.0
        chan_weights[name] = validate_finite_float(
            f"weights[{name!r}]", w, strictly_positive=True
        )

    max_len = max(b.num_samples for b in validated.values())
    if max_len == 0:
        empty_tracks = {n: AudioBuffer.silence(0) for n in names}
        return DialogueAutomixResult(
            tracks=empty_tracks,
            mix=AudioBuffer.silence(0),
            gain_lanes={n: AutomationLane(points=[]) for n in names},
            pre_level_db={n: 0.0 for n in names},
            mean_attenuation_db={n: 0.0 for n in names},
        )

    padded = {n: _pad_to_length(validated[n], max_len) for n in names}
    hop_samples = max(32, round((hop_v / 1000.0) * SAMPLE_RATE))
    win_samples = max(hop_samples, round(0.030 * SAMPLE_RATE))
    n_frames = max(1, (max_len + hop_samples - 1) // hop_samples)
    hop_sec = hop_samples / float(SAMPLE_RATE)
    sil_lin = 10.0 ** (sil_db / 20.0)

    # Compute per-frame RMS envelopes and active-speech pre-leveling gain
    pre_level_db: dict[str, float] = {}
    leveled_data: dict[str, np.ndarray] = {}
    rms_matrix = np.zeros((len(names), n_frames), dtype=np.float64)

    for idx, name in enumerate(names):
        arr = padded[name]
        mono_sq = 0.5 * (
            arr[0].astype(np.float64) ** 2 + arr[1].astype(np.float64) ** 2
        )
        # Cumulative-sum windowed RMS at hop centers
        cs = np.empty(max_len + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(mono_sq, out=cs[1:])
        half_w = win_samples // 2
        centers = np.minimum(np.arange(n_frames) * hop_samples, max_len - 1)
        starts = np.maximum(0, centers - half_w)
        ends = np.minimum(max_len, centers + half_w + 1)
        frame_rms = np.sqrt(
            np.maximum(0.0, (cs[ends] - cs[starts]) / np.maximum(1, ends - starts))
        )

        gain_pre = 0.0
        if level_match:
            active = frame_rms[frame_rms >= sil_lin]
            if active.size > 0:
                active_rms = float(np.sqrt(np.mean(active * active)))
                active_db = 20.0 * np.log10(max(active_rms, 1e-12))
                gain_pre = float(np.clip(target_db - active_db, -max_cut, max_boost))
        pre_level_db[name] = round(gain_pre, 3)
        pre_lin = float(10.0 ** (gain_pre / 20.0))
        leveled_data[name] = (arr * np.float32(pre_lin)).astype(np.float32)
        rms_matrix[idx] = frame_rms * pre_lin * chan_weights[name]

    # Dugan gain-sharing per frame
    eps = max(sil_lin * 0.25, 1e-7)
    weighted_rms = rms_matrix + eps
    sum_rms = np.sum(weighted_rms, axis=0, keepdims=True)
    # Silence mask: when all channels are below silence_threshold_db, hold gentle equal share
    all_silent = np.max(rms_matrix, axis=0) < sil_lin
    raw_share = np.where(
        all_silent[np.newaxis, :],
        1.0 / float(len(names)),
        weighted_rms / np.maximum(sum_rms, 1e-12),
    )

    # Convert share to dB, apply strength and floor at -max_attenuation_db
    raw_gain_db = 20.0 * np.log10(np.maximum(raw_share, 1e-6)) * strength_v
    raw_gain_db = np.clip(raw_gain_db, -max_atten, 0.0)

    tl = timeline or Timeline()
    frame_times = (np.arange(n_frames, dtype=np.float64) * hop_samples) / float(
        SAMPLE_RATE
    )
    sample_times = np.arange(max_len, dtype=np.float64) / float(SAMPLE_RATE)

    out_tracks: dict[str, AudioBuffer] = {}
    gain_lanes: dict[str, AutomationLane] = {}
    mean_atten: dict[str, float] = {}
    mix_acc = np.zeros((2, max_len), dtype=np.float64)

    for idx, name in enumerate(names):
        if len(names) == 1 or max_atten <= 0.0 or strength_v <= 0.0:
            smoothed_db = np.zeros(n_frames, dtype=np.float64)
        else:
            smoothed_db = _smooth_gain_db_asymmetric(
                raw_gain_db[idx],
                hop_sec=hop_sec,
                attack_ms=att_ms,
                release_ms=rel_ms,
            )
        sample_db = np.interp(sample_times, frame_times, smoothed_db)
        gain_lin = (10.0 ** (sample_db / 20.0)).astype(np.float32)
        proc = (leveled_data[name] * gain_lin[np.newaxis, :]).astype(np.float32)
        out_tracks[name] = AudioBuffer(proc)
        mix_acc += proc.astype(np.float64)
        mean_atten[name] = round(float(-np.mean(smoothed_db)), 3)
        gain_lanes[name] = AutomationLane(
            points=[
                AutomationPoint(
                    beat=round(float(tl.seconds_to_beats(float(t))), 6),
                    value=round(float(g), 4),
                )
                for t, g in zip(frame_times, smoothed_db, strict=True)
            ]
        )

    return DialogueAutomixResult(
        tracks=out_tracks,
        mix=AudioBuffer(mix_acc.astype(np.float32)),
        gain_lanes=gain_lanes,
        pre_level_db=pre_level_db,
        mean_attenuation_db=mean_atten,
    )


__all__ = [
    "DialogueAutomixResult",
    "dialogue_automix",
]
