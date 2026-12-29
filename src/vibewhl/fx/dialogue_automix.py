"""Multitrack Dugan-style gain-sharing and loudness-balanced dialogue automixer."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)
from vibewhl.core.timeline import Timeline

_RMS_FRAME_BATCH = 1024
_APPLY_CHUNK_SAMPLES = 65536
_AUTOMATION_RDP_TOLERANCE_DB = 0.1


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


@dataclass
class DialogueAutomixResult:
    """Output of :func:`dialogue_automix`."""

    tracks: dict[str, AudioBuffer]
    mix: AudioBuffer
    gain_lanes: dict[str, AutomationLane] = field(default_factory=dict)
    pre_level_db: dict[str, float] = field(default_factory=dict)
    mean_attenuation_db: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize automix metadata, levels, and gain lanes to a JSON-safe dict."""
        return _sanitize_json(
            {
                "tracks": {
                    name: {
                        "num_samples": buf.num_samples,
                        "sample_rate": buf.sample_rate,
                        "duration_seconds": buf.duration_seconds,
                    }
                    for name, buf in self.tracks.items()
                },
                "mix": {
                    "num_samples": self.mix.num_samples,
                    "sample_rate": self.mix.sample_rate,
                    "duration_seconds": self.mix.duration_seconds,
                },
                "pre_level_db": dict(self.pre_level_db),
                "mean_attenuation_db": dict(self.mean_attenuation_db),
                "gain_lanes": {
                    name: {
                        "num_points": len(lane.points),
                        "points": [
                            {"beat": pt.beat, "value": pt.value} for pt in lane.points
                        ],
                    }
                    for name, lane in self.gain_lanes.items()
                },
            }
        )

    def to_json(self, *, compact: bool = False) -> str:
        """Serialize automix metadata and gain lanes to JSON."""
        payload = self.to_dict()
        if compact:
            return json.dumps(payload, separators=(",", ":"), allow_nan=False)
        return json.dumps(payload, indent=2, allow_nan=False)


def _compute_frame_rms_chunked(
    data: np.ndarray,
    *,
    max_len: int,
    hop_samples: int,
    win_samples: int,
    n_frames: int,
) -> np.ndarray:
    """Compute per-frame stereo RMS in bounded-memory chunks without full-buffer float64 copies."""
    src_len = int(data.shape[1])
    half_w = win_samples // 2
    frame_rms = np.zeros(n_frames, dtype=np.float32)
    if src_len == 0:
        return frame_rms

    for f0 in range(0, n_frames, _RMS_FRAME_BATCH):
        f1 = min(n_frames, f0 + _RMS_FRAME_BATCH)
        centers = np.minimum(
            np.arange(f0, f1, dtype=np.int64) * hop_samples, max_len - 1
        )
        starts = np.maximum(0, centers - half_w)
        ends = np.minimum(max_len, centers + half_w + 1)
        denom = np.maximum(1, ends - starts)

        samp_lo = int(starts[0])
        samp_hi = min(src_len, int(ends[-1]))
        if samp_hi <= samp_lo:
            continue

        chunk_l = data[0, samp_lo:samp_hi]
        chunk_r = data[1, samp_lo:samp_hi]
        mono_sq = np.empty(samp_hi - samp_lo, dtype=np.float32)
        np.multiply(chunk_l, chunk_l, out=mono_sq)
        mono_sq += chunk_r * chunk_r
        mono_sq *= np.float32(0.5)

        cs = np.empty(mono_sq.size + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(mono_sq, dtype=np.float64, out=cs[1:])

        rel_starts = np.clip(starts - samp_lo, 0, mono_sq.size)
        rel_ends = np.clip(ends - samp_lo, 0, mono_sq.size)
        energy = np.maximum(0.0, cs[rel_ends] - cs[rel_starts])
        frame_rms[f0:f1] = np.sqrt(energy / denom).astype(np.float32)

    return frame_rms


def _simplify_gain_curve(
    times: np.ndarray,
    values_db: np.ndarray,
    *,
    tolerance_db: float = _AUTOMATION_RDP_TOLERANCE_DB,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative Ramer-Douglas-Peucker simplification using vertical dB deviation tolerance."""
    n = int(values_db.size)
    if n <= 2:
        return times, values_db

    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]

    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        t_lo = float(times[lo])
        dt = float(times[hi]) - t_lo
        v_lo = float(values_db[lo])
        dv = float(values_db[hi]) - v_lo
        if dt <= 0.0:
            errs = np.abs(values_db[lo + 1 : hi] - v_lo)
        else:
            frac = (times[lo + 1 : hi] - t_lo) / dt
            interp = v_lo + frac * dv
            errs = np.abs(values_db[lo + 1 : hi] - interp)
        rel_idx = int(np.argmax(errs))
        if float(errs[rel_idx]) > tolerance_db:
            mid = lo + 1 + rel_idx
            keep[mid] = True
            stack.append((lo, mid))
            stack.append((mid, hi))

    return times[keep], values_db[keep]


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
        return gain_db.astype(np.float32, copy=True)
    att_s = max(1e-4, attack_ms / 1000.0)
    rel_s = max(1e-4, release_ms / 1000.0)
    a_att = float(np.exp(-hop_sec / att_s))
    a_rel = float(np.exp(-hop_sec / rel_s))
    out = np.empty(n, dtype=np.float32)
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
    if timeline is not None and not isinstance(timeline, Timeline):
        raise TypeValidationError(
            f"timeline must be a Timeline or None, got {type(timeline).__name__}",
            parameter="timeline",
            expected_type="Timeline",
            actual_type=type(timeline).__name__,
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

    names: list[str] = []
    validated: dict[str, AudioBuffer] = {}
    for raw_name, buf in tracks.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ParameterValidationError(
                f"Track key must be a non-empty string, got {raw_name!r}.",
                parameter="tracks",
                value=raw_name,
            )
        names.append(raw_name)
        validated[raw_name] = validate_audio_buffer(
            buf, parameter=f"tracks[{raw_name!r}]"
        )

    chan_weights: dict[str, float] = {}
    if weights is not None:
        if not isinstance(weights, Mapping):
            raise TypeValidationError(
                f"weights must be a mapping of track name to positive float, got {type(weights).__name__}",
                parameter="weights",
                expected_type="Mapping[str, float]",
                actual_type=type(weights).__name__,
            )
        unknown_keys = sorted(set(weights.keys()) - set(names))
        if unknown_keys:
            raise LookupValidationError(
                f"Unknown track key(s) in weights: {unknown_keys}. Valid tracks: {sorted(names)}",
                key=unknown_keys[0],
                valid_values=sorted(names),
            )
        for name in names:
            raw_w = weights.get(name, 1.0)
            if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)):
                raise TypeValidationError(
                    f"weights[{name!r}] must be a finite positive float, got {type(raw_w).__name__}",
                    parameter=f"weights[{name!r}]",
                    expected_type="float",
                    actual_type=type(raw_w).__name__,
                )
            chan_weights[name] = validate_finite_float(
                f"weights[{name!r}]", float(raw_w), strictly_positive=True
            )
    else:
        for name in names:
            chan_weights[name] = 1.0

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

    hop_samples = max(32, round((hop_v / 1000.0) * SAMPLE_RATE))
    win_samples = max(hop_samples, round(0.030 * SAMPLE_RATE))
    n_frames = max(1, (max_len + hop_samples - 1) // hop_samples)
    hop_sec = hop_samples / float(SAMPLE_RATE)
    sil_lin = 10.0 ** (sil_db / 20.0)

    # Compute per-frame RMS envelopes and active-speech pre-leveling gain without full-length copies
    pre_level_db: dict[str, float] = {}
    pre_lin_gains: dict[str, float] = {}
    rms_matrix = np.zeros((len(names), n_frames), dtype=np.float32)

    for idx, name in enumerate(names):
        arr = validated[name].data.astype(np.float32, copy=False)
        frame_rms = _compute_frame_rms_chunked(
            arr,
            max_len=max_len,
            hop_samples=hop_samples,
            win_samples=win_samples,
            n_frames=n_frames,
        )

        gain_pre = 0.0
        if level_match:
            active = frame_rms[frame_rms >= sil_lin]
            if active.size > 0:
                active_rms = float(np.sqrt(np.mean(active.astype(np.float64) ** 2)))
                active_db = 20.0 * np.log10(max(active_rms, 1e-12))
                gain_pre = float(np.clip(target_db - active_db, -max_cut, max_boost))
        pre_level_db[name] = round(gain_pre, 3)
        pre_lin = float(10.0 ** (gain_pre / 20.0))
        pre_lin_gains[name] = pre_lin
        rms_matrix[idx] = frame_rms * np.float32(pre_lin * chan_weights[name])

    # Dugan gain-sharing per frame
    eps = np.float32(max(sil_lin * 0.25, 1e-7))
    weighted_rms = rms_matrix + eps
    sum_rms = np.sum(weighted_rms, axis=0, keepdims=True, dtype=np.float32)
    all_silent = np.max(rms_matrix, axis=0) < sil_lin
    raw_share = np.where(
        all_silent[np.newaxis, :],
        np.float32(1.0 / float(len(names))),
        weighted_rms / np.maximum(sum_rms, np.float32(1e-12)),
    )

    # Convert share to dB, apply strength and floor at -max_attenuation_db
    raw_gain_db = (
        np.float32(20.0 * strength_v)
        * np.log10(np.maximum(raw_share, np.float32(1e-6)))
    ).astype(np.float32, copy=False)
    np.clip(raw_gain_db, np.float32(-max_atten), np.float32(0.0), out=raw_gain_db)

    tl = timeline or Timeline()
    frame_times = (np.arange(n_frames, dtype=np.float64) * hop_samples) / float(
        SAMPLE_RATE
    )
    inv_sr = 1.0 / float(SAMPLE_RATE)

    out_tracks: dict[str, AudioBuffer] = {}
    gain_lanes: dict[str, AutomationLane] = {}
    mean_atten: dict[str, float] = {}
    mix_acc = np.zeros((2, max_len), dtype=np.float32)

    for idx, name in enumerate(names):
        if len(names) == 1 or max_atten <= 0.0 or strength_v <= 0.0:
            smoothed_db = np.zeros(n_frames, dtype=np.float32)
        else:
            smoothed_db = _smooth_gain_db_asymmetric(
                raw_gain_db[idx],
                hop_sec=hop_sec,
                attack_ms=att_ms,
                release_ms=rel_ms,
            )

        src = validated[name].data.astype(np.float32, copy=False)
        src_len = int(src.shape[1])
        proc = np.zeros((2, max_len), dtype=np.float32)
        pre_lin_f32 = np.float32(pre_lin_gains[name])

        for c0 in range(0, src_len, _APPLY_CHUNK_SAMPLES):
            c1 = min(src_len, c0 + _APPLY_CHUNK_SAMPLES)
            chunk_times = np.arange(c0, c1, dtype=np.float64) * inv_sr
            chunk_db = np.interp(chunk_times, frame_times, smoothed_db).astype(
                np.float32, copy=False
            )
            gain_lin = (
                pre_lin_f32 * np.power(np.float32(10.0), chunk_db * np.float32(0.05))
            ).astype(np.float32, copy=False)
            np.multiply(src[0, c0:c1], gain_lin, out=proc[0, c0:c1])
            np.multiply(src[1, c0:c1], gain_lin, out=proc[1, c0:c1])
            mix_acc[:, c0:c1] += proc[:, c0:c1]

        out_tracks[name] = AudioBuffer(proc)
        mean_atten[name] = round(float(-np.mean(smoothed_db)), 3)

        simp_t, simp_g = _simplify_gain_curve(
            frame_times,
            smoothed_db.astype(np.float64, copy=False),
            tolerance_db=_AUTOMATION_RDP_TOLERANCE_DB,
        )
        gain_lanes[name] = AutomationLane(
            points=[
                AutomationPoint(
                    beat=round(float(tl.seconds_to_beats(float(t))), 6),
                    value=round(float(g), 4),
                )
                for t, g in zip(simp_t, simp_g, strict=True)
            ]
        )

    return DialogueAutomixResult(
        tracks=out_tracks,
        mix=AudioBuffer(mix_acc),
        gain_lanes=gain_lanes,
        pre_level_db=pre_level_db,
        mean_attenuation_db=mean_atten,
    )


__all__ = [
    "DialogueAutomixResult",
    "dialogue_automix",
]
