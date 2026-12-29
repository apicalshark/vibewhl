"""Non-destructive monophonic pitch-map note editor for AudioClip (E5).

Segments monophonic audio into editable :class:`PitchNote` blobs with per-note
pitch shift, pitch drift scaling, vibrato depth, formant shift, gain, and timing
controls, renders non-destructively back to stereo :class:`AudioBuffer`, and
exports expressive :class:`NoteEvent` sequences with :class:`NoteExpression`.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
from scipy import fft as sp_fft

from vibewhl.core.buffer import (
    CHANNELS,
    SAMPLE_RATE,
    AudioBuffer,
    validate_audio_buffer,
)
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.timeline import NoteEvent, NoteExpression, Timeline


@dataclass(frozen=True)
class PitchNote:
    """Single editable monophonic note blob inside an :class:`AudioPitchMap`."""

    start_sec: float
    end_sec: float
    detected_midi: float
    pitch_shift_semitones: float = 0.0
    drift_scale: float = 1.0
    vibrato_depth: float = 1.0
    formant_shift_semitones: float = 0.0
    gain_db: float = 0.0
    time_offset_sec: float = 0.0
    duration_scale: float = 1.0
    confidence: float = 1.0
    muted: bool = False
    voice_id: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.start_sec) or self.start_sec < 0.0:
            raise ParameterValidationError(
                f"PitchNote.start_sec must be finite and >= 0, got {self.start_sec}"
            )
        if not math.isfinite(self.end_sec) or self.end_sec <= self.start_sec:
            raise ParameterValidationError(
                f"PitchNote.end_sec ({self.end_sec}) must be > start_sec ({self.start_sec})"
            )
        if not math.isfinite(self.detected_midi) or not (
            0.0 <= self.detected_midi <= 127.0
        ):
            raise ParameterValidationError(
                f"PitchNote.detected_midi must be finite and in [0, 127], got {self.detected_midi}",
                parameter="detected_midi",
                value=self.detected_midi,
                valid_range="0..127",
            )
        for _fname, _fval in (
            ("pitch_shift_semitones", self.pitch_shift_semitones),
            ("drift_scale", self.drift_scale),
            ("vibrato_depth", self.vibrato_depth),
            ("formant_shift_semitones", self.formant_shift_semitones),
            ("gain_db", self.gain_db),
            ("time_offset_sec", self.time_offset_sec),
            ("confidence", self.confidence),
        ):
            if not math.isfinite(_fval):
                raise ParameterValidationError(
                    f"PitchNote.{_fname} must be finite, got {_fval}",
                    parameter=_fname,
                    value=_fval,
                )
        if not math.isfinite(self.duration_scale) or self.duration_scale <= 0.0:
            raise ParameterValidationError(
                f"PitchNote.duration_scale must be > 0, got {self.duration_scale}"
            )

    @property
    def duration_sec(self) -> float:
        return float(self.end_sec - self.start_sec)

    @property
    def target_midi(self) -> float:
        return float(self.detected_midi + self.pitch_shift_semitones)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_sec": round(float(self.start_sec), 6),
            "end_sec": round(float(self.end_sec), 6),
            "detected_midi": round(float(self.detected_midi), 4),
            "pitch_shift_semitones": round(float(self.pitch_shift_semitones), 4),
            "drift_scale": round(float(self.drift_scale), 4),
            "vibrato_depth": round(float(self.vibrato_depth), 4),
            "formant_shift_semitones": round(float(self.formant_shift_semitones), 4),
            "gain_db": round(float(self.gain_db), 4),
            "time_offset_sec": round(float(self.time_offset_sec), 6),
            "duration_scale": round(float(self.duration_scale), 4),
            "confidence": round(float(self.confidence), 4),
            "muted": bool(self.muted),
            "voice_id": int(self.voice_id),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PitchNote:
        if not isinstance(data, Mapping):
            raise TypeValidationError(
                f"PitchNote.from_dict expects a mapping, got {type(data).__name__}"
            )
        try:
            return cls(
                start_sec=float(data["start_sec"]),
                end_sec=float(data["end_sec"]),
                detected_midi=float(data["detected_midi"]),
                pitch_shift_semitones=float(data.get("pitch_shift_semitones", 0.0)),
                drift_scale=float(data.get("drift_scale", 1.0)),
                vibrato_depth=float(data.get("vibrato_depth", 1.0)),
                formant_shift_semitones=float(data.get("formant_shift_semitones", 0.0)),
                gain_db=float(data.get("gain_db", 0.0)),
                time_offset_sec=float(data.get("time_offset_sec", 0.0)),
                duration_scale=float(data.get("duration_scale", 1.0)),
                confidence=float(data.get("confidence", 1.0)),
                muted=bool(data.get("muted", False)),
                voice_id=int(data.get("voice_id", 0)),
            )
        except ParameterValidationError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise ParameterValidationError(f"Invalid PitchNote payload: {exc}") from exc


def _estimate_frame_f0_autocorr(
    frame: np.ndarray,
    sr: int,
    fmin_hz: float,
    fmax_hz: float,
) -> tuple[float, float]:
    """Lightweight normalized autocorrelation F0 estimator returning ``(hz, confidence)``."""
    energy = float(np.dot(frame, frame))
    if energy < 1e-8:
        return 0.0, 0.0
    x = frame - float(np.mean(frame))
    n = len(x)
    min_lag = max(2, int(sr / max(fmax_hz, 20.0)))
    max_lag = min(n - 2, int(sr / max(fmin_hz, 20.0)))
    if max_lag <= min_lag:
        return 0.0, 0.0
    # FFT-based autocorrelation
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
    ac0 = float(ac[0])
    if ac0 <= 1e-12:
        return 0.0, 0.0
    sub = ac[min_lag : max_lag + 1] / ac0
    peak_rel = int(np.argmax(sub))
    conf = float(sub[peak_rel])
    if conf < 0.35:
        return 0.0, conf
    lag = min_lag + peak_rel
    # Parabolic interpolation around lag
    if 0 < peak_rel < len(sub) - 1:
        y0, y1, y2 = (
            float(sub[peak_rel - 1]),
            float(sub[peak_rel]),
            float(sub[peak_rel + 1]),
        )
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            lag_f = lag + 0.5 * (y0 - y2) / denom
        else:
            lag_f = float(lag)
    else:
        lag_f = float(lag)
    return float(sr) / max(lag_f, 1.0), conf


_PITCH_MAP_CHUNK_FRAMES: int = 128


def _estimate_chunk_f0_autocorr(
    frames_f32: np.ndarray,
    sr: int,
    min_lag: int,
    max_lag: int,
    hann_f32: np.ndarray,
    rms_thresh: float,
    n_fft: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized chunked float32 FFT autocorrelation F0 estimator for ``(B, W)`` frames."""
    n_chunk = frames_f32.shape[0]
    hz_out = np.zeros(n_chunk, dtype=np.float64)
    conf_out = np.zeros(n_chunk, dtype=np.float64)
    if n_chunk == 0:
        return hz_out, conf_out

    rms_sq = np.mean(frames_f32 * frames_f32, axis=1, dtype=np.float64)
    active_idx = np.flatnonzero(rms_sq >= (rms_thresh * rms_thresh))
    if active_idx.size == 0:
        return hz_out, conf_out

    windowed = frames_f32[active_idx] * hann_f32[np.newaxis, :]
    energies = np.einsum("ij,ij->i", windowed, windowed, optimize=True).astype(
        np.float64
    )
    en_mask = energies >= 1e-8
    if not np.any(en_mask):
        return hz_out, conf_out

    active_idx = active_idx[en_mask]
    w_act = windowed[en_mask]
    x = w_act - np.mean(w_act, axis=1, keepdims=True)

    spec = sp_fft.rfft(x, n=n_fft, axis=1)
    power = spec.real * spec.real + spec.imag * spec.imag
    ac = sp_fft.irfft(power, n=n_fft, axis=1)[:, : max_lag + 1]

    ac0 = ac[:, 0].astype(np.float64)
    ac0_mask = ac0 > 1e-12
    if not np.any(ac0_mask):
        return hz_out, conf_out

    active_idx = active_idx[ac0_mask]
    ac = ac[ac0_mask]
    ac0 = ac0[ac0_mask]

    sub = ac[:, min_lag : max_lag + 1].astype(np.float64) / ac0[:, np.newaxis]
    peak_rel = np.argmax(sub, axis=1)
    rows = np.arange(sub.shape[0])
    conf = sub[rows, peak_rel]

    voiced_mask = conf >= 0.35
    if not np.any(voiced_mask):
        return hz_out, conf_out

    v_idx = active_idx[voiced_mask]
    v_sub = sub[voiced_mask]
    v_peak = peak_rel[voiced_mask]
    v_conf = conf[voiced_mask]

    lag_f = (min_lag + v_peak).astype(np.float64)
    n_sub = v_sub.shape[1]
    interp_mask = (v_peak > 0) & (v_peak < n_sub - 1)
    if np.any(interp_mask):
        im_rows = np.flatnonzero(interp_mask)
        im_peaks = v_peak[interp_mask]
        y0 = v_sub[im_rows, im_peaks - 1]
        y1 = v_sub[im_rows, im_peaks]
        y2 = v_sub[im_rows, im_peaks + 1]
        denom = y0 - 2.0 * y1 + y2
        good = np.abs(denom) > 1e-12
        if np.any(good):
            g_rows = im_rows[good]
            lag_f[g_rows] += 0.5 * (y0[good] - y2[good]) / denom[good]

    hz_out[v_idx] = float(sr) / np.maximum(lag_f, 1.0)
    conf_out[v_idx] = v_conf
    return hz_out, conf_out


def _analyze_polyphonic_harmonic_comb(
    mono: np.ndarray,
    sr: int,
    *,
    fmin_hz: float,
    fmax_hz: float,
    min_note_sec: float,
    pitch_change_semitones: float,
    rms_thresh: float,
    max_polyphony: int,
) -> list[PitchNote]:
    """Iterative harmonic-comb multi-F0 tracker returning polyphonic PitchNote list."""
    from scipy import signal

    n = len(mono)
    n_fft = 4096
    hop = 512
    _freqs, times, zxx = signal.stft(
        mono.astype(np.float64, copy=False),
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(zxx)  # (F, T)
    n_bins, n_frames = mag.shape
    if n_frames == 0:
        return []

    df = float(sr) / float(n_fft)
    midi_lo = max(21, math.floor(69.0 + 12.0 * math.log2(max(20.0, fmin_hz) / 440.0)))
    midi_hi = min(
        108, math.ceil(69.0 + 12.0 * math.log2(max(fmin_hz + 1.0, fmax_hz) / 440.0))
    )
    if midi_hi < midi_lo:
        return []

    cand_midis = np.arange(midi_lo, midi_hi + 1, dtype=np.float64)
    cand_hz = 440.0 * (2.0 ** ((cand_midis - 69.0) / 12.0))
    n_cand = len(cand_midis)
    n_harm = 8
    harm_weights = np.array(
        [1.0 / (h**0.7) for h in range(1, n_harm + 1)], dtype=np.float64
    )

    comb = np.zeros((n_cand, n_bins), dtype=np.float64)
    fund_bins = np.zeros(n_cand, dtype=np.int32)
    nyq = 0.5 * float(sr)
    for ci, f0 in enumerate(cand_hz):
        fund_bins[ci] = min(n_bins - 1, max(1, round(f0 / df)))
        w_sum = 0.0
        for h_idx in range(n_harm):
            h = h_idx + 1
            fh = f0 * h
            if fh >= nyq * 0.95:
                break
            b_center = fh / df
            sigma = max(0.85, 0.015 * fh / df)
            b0 = max(1, math.floor(b_center - 3.0 * sigma))
            b1 = min(n_bins - 1, math.ceil(b_center + 3.0 * sigma))
            bins_slice = np.arange(b0, b1 + 1, dtype=np.float64)
            lobe = np.exp(-0.5 * ((bins_slice - b_center) / sigma) ** 2)
            comb[ci, b0 : b1 + 1] = np.maximum(
                comb[ci, b0 : b1 + 1], harm_weights[h_idx] * lobe
            )
            w_sum += harm_weights[h_idx]
        if w_sum > 0.0:
            comb[ci] /= w_sum

    # Compute per-frame RMS to skip silent frames
    frame_dets: list[list[tuple[float, float]]] = []
    max_voices = max(1, int(max_polyphony))
    for t_idx in range(n_frames):
        col = mag[:, t_idx]
        frame_rms = float(np.sqrt(np.mean(col * col))) / math.sqrt(float(n_fft))
        if frame_rms < rms_thresh * 0.25 or float(np.max(col)) <= 1e-8:
            frame_dets.append([])
            continue
        res = col.copy()
        dets: list[tuple[float, float]] = []
        first_score = 0.0
        for _ in range(max_voices):
            scores = comb @ res
            best_ci = int(np.argmax(scores))
            best_score = float(scores[best_ci])
            if best_score <= 1e-6:
                break
            if not dets:
                first_score = best_score
            elif best_score < first_score * 0.18:
                break
            # Verify fundamental has non-negligible energy to reject phantom subharmonics
            fb = int(fund_bins[best_ci])
            f_lo = max(1, fb - 2)
            f_hi = min(n_bins, fb + 3)
            fund_peak = float(np.max(res[f_lo:f_hi]))
            if fund_peak < best_score * 0.15:
                # Suppress candidate and continue
                res[f_lo:f_hi] *= 0.2
                continue
            cand_m = float(cand_midis[best_ci])
            # Reject near-duplicate within 0.9 semitones of already selected pitch in this frame
            if any(abs(cand_m - prev_m) < 0.9 for prev_m, _ in dets):
                break
            conf = float(min(1.0, best_score / max(first_score, 1e-9)))
            dets.append((cand_m, conf))
            # Iterative harmonic cancellation on residual magnitude
            f0 = float(cand_hz[best_ci])
            for h in range(1, n_harm + 1):
                fh = f0 * h
                if fh >= nyq * 0.95:
                    break
                bc = fh / df
                sig = max(1.0, 0.018 * fh / df)
                b0 = max(1, math.floor(bc - 2.5 * sig))
                b1 = min(n_bins - 1, math.ceil(bc + 2.5 * sig))
                lobe = np.exp(
                    -0.5 * ((np.arange(b0, b1 + 1, dtype=np.float64) - bc) / sig) ** 2
                )
                res[b0 : b1 + 1] *= np.maximum(0.0, 1.0 - lobe)
        frame_dets.append(dets)

    # Track active polyphonic voices across frames
    # Active track: [voice_id, start_frame, last_frame, midi_list, conf_sum, conf_cnt]
    active_tracks: list[list[Any]] = []
    finished: list[list[Any]] = []
    next_voice_id = 0
    pitch_tol = max(0.5, float(pitch_change_semitones))

    for t_idx, dets in enumerate(frame_dets):
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        # Greedy nearest-pitch assignment
        pairs: list[tuple[float, int, int]] = []
        for ti, trk in enumerate(active_tracks):
            cur_med = float(np.median(trk[3]))
            for di, (m_val, _) in enumerate(dets):
                dist = abs(m_val - cur_med)
                if dist <= pitch_tol:
                    pairs.append((dist, ti, di))
        pairs.sort(key=lambda p: p[0])
        for _, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti)
            used_dets.add(di)
            m_val, c_val = dets[di]
            active_tracks[ti][2] = t_idx
            active_tracks[ti][3].append(m_val)
            active_tracks[ti][4] += c_val
            active_tracks[ti][5] += 1

        # Retire unmatched tracks that have been silent for > 1 frame
        still_active: list[list[Any]] = []
        for ti, trk in enumerate(active_tracks):
            if ti in used_tracks or (t_idx - int(trk[2])) <= 1:
                still_active.append(trk)
            else:
                finished.append(trk)
        active_tracks = still_active

        # Spawn new tracks for unmatched detections
        for di, (m_val, c_val) in enumerate(dets):
            if di in used_dets:
                continue
            active_tracks.append([next_voice_id, t_idx, t_idx, [m_val], c_val, 1])
            next_voice_id += 1

    finished.extend(active_tracks)

    notes: list[PitchNote] = []
    total_sec = float(n) / float(sr)
    for trk in finished:
        vid, f0_i, f1_i, m_list, c_sum, c_cnt = trk
        t0 = max(0.0, float(times[f0_i]) - 0.5 * hop / float(sr))
        t1 = min(total_sec, float(times[f1_i]) + 0.5 * hop / float(sr))
        if t1 - t0 >= float(min_note_sec):
            notes.append(
                PitchNote(
                    start_sec=round(t0, 6),
                    end_sec=round(t1, 6),
                    detected_midi=round(float(np.median(m_list)), 4),
                    confidence=round(float(c_sum) / max(1, int(c_cnt)), 4),
                    voice_id=int(vid),
                )
            )
    notes.sort(key=lambda pn: (pn.start_sec, pn.detected_midi, pn.voice_id))
    return notes


@dataclass
class AudioPitchMap:
    """Non-destructive monophonic or polyphonic pitch-map attached to an :class:`AudioClip`."""

    notes: list[PitchNote] = field(default_factory=list)
    sample_rate: int = SAMPLE_RATE
    mode: Literal["monophonic", "polyphonic"] = "monophonic"

    def __post_init__(self) -> None:
        m = str(self.mode).strip().lower()
        if m not in ("monophonic", "polyphonic"):
            raise ParameterValidationError(
                f"AudioPitchMap.mode must be 'monophonic' or 'polyphonic', got {self.mode!r}"
            )
        self.mode = m  # type: ignore[assignment]

    @classmethod
    def analyze(
        cls,
        buf: AudioBuffer,
        *,
        fmin_hz: float = 65.0,
        fmax_hz: float = 1200.0,
        min_note_sec: float = 0.05,
        pitch_change_semitones: float = 0.75,
        rms_threshold_db: float = -45.0,
        mode: Literal["monophonic", "polyphonic"] = "monophonic",
        max_polyphony: int = 6,
    ) -> AudioPitchMap:
        """Segment monophonic or polyphonic ``buf`` into editable :class:`PitchNote` blobs."""
        validate_audio_buffer(buf, parameter="buf")
        if not math.isfinite(float(fmin_hz)) or float(fmin_hz) <= 0.0:
            raise ParameterValidationError(
                f"fmin_hz must be finite and > 0, got {fmin_hz}",
                parameter="fmin_hz",
                value=fmin_hz,
            )
        if not math.isfinite(float(fmax_hz)) or float(fmax_hz) <= 0.0:
            raise ParameterValidationError(
                f"fmax_hz must be finite and > 0, got {fmax_hz}",
                parameter="fmax_hz",
                value=fmax_hz,
            )
        if not math.isfinite(float(min_note_sec)) or float(min_note_sec) <= 0.0:
            raise ParameterValidationError(
                f"min_note_sec must be finite and > 0, got {min_note_sec}",
                parameter="min_note_sec",
                value=min_note_sec,
            )
        if (
            not math.isfinite(float(pitch_change_semitones))
            or float(pitch_change_semitones) <= 0.0
        ):
            raise ParameterValidationError(
                f"pitch_change_semitones must be finite and > 0, got {pitch_change_semitones}",
                parameter="pitch_change_semitones",
                value=pitch_change_semitones,
            )
        if not math.isfinite(float(rms_threshold_db)):
            raise ParameterValidationError(
                f"rms_threshold_db must be finite, got {rms_threshold_db}",
                parameter="rms_threshold_db",
                value=rms_threshold_db,
            )
        if int(max_polyphony) < 1:
            raise ParameterValidationError(
                f"max_polyphony must be >= 1, got {max_polyphony}",
                parameter="max_polyphony",
                value=max_polyphony,
            )
        mode_norm = str(mode).strip().lower()
        if mode_norm not in ("monophonic", "polyphonic"):
            raise ParameterValidationError(
                f"AudioPitchMap.analyze mode must be 'monophonic' or 'polyphonic', got {mode!r}"
            )
        sr = int(buf.sample_rate)
        n = buf.num_samples
        if n < 512:
            return cls(notes=[], sample_rate=sr, mode=mode_norm)  # type: ignore[arg-type]

        mono = np.float32(0.5) * (
            buf.data[0].astype(np.float32, copy=False)
            + buf.data[1].astype(np.float32, copy=False)
        )
        rms_thresh = 10.0 ** (float(rms_threshold_db) / 20.0)

        if mode_norm == "polyphonic":
            poly_notes = _analyze_polyphonic_harmonic_comb(
                mono,
                sr,
                fmin_hz=fmin_hz,
                fmax_hz=fmax_hz,
                min_note_sec=min_note_sec,
                pitch_change_semitones=pitch_change_semitones,
                rms_thresh=rms_thresh,
                max_polyphony=max_polyphony,
            )
            return cls(notes=poly_notes, sample_rate=sr, mode="polyphonic")

        win = 2048
        hop = 512
        min_lag = max(2, int(sr / max(fmax_hz, 20.0)))
        max_lag = min(win - 2, int(sr / max(fmin_hz, 20.0)))
        if max_lag <= min_lag:
            return cls(notes=[], sample_rate=sr, mode="monophonic")
        if n < win:
            padded = np.zeros(win, dtype=np.float32)
            padded[:n] = mono
            frames_view = padded[np.newaxis, :]
        else:
            frames_view = np.lib.stride_tricks.sliding_window_view(mono, win)[::hop]
        n_frames = int(frames_view.shape[0])
        midis = np.full(n_frames, np.nan, dtype=np.float64)
        confs = np.zeros(n_frames, dtype=np.float64)
        hann_f32 = np.hanning(win).astype(np.float32)
        n_fft = 1 << (2 * win - 1).bit_length()

        for c0 in range(0, n_frames, _PITCH_MAP_CHUNK_FRAMES):
            c1 = min(n_frames, c0 + _PITCH_MAP_CHUNK_FRAMES)
            hz_c, conf_c = _estimate_chunk_f0_autocorr(
                frames_view[c0:c1],
                sr,
                min_lag,
                max_lag,
                hann_f32,
                rms_thresh,
                n_fft,
            )
            voiced = hz_c > 0.0
            if np.any(voiced):
                midis[c0:c1][voiced] = 69.0 + 12.0 * np.log2(hz_c[voiced] / 440.0)
                confs[c0:c1][voiced] = conf_c[voiced]

        # Segment contiguous voiced frames with pitch stability (O(1) running median)
        notes: list[PitchNote] = []
        pitch_tol = float(pitch_change_semitones)
        min_note = float(min_note_sec)
        i = 0
        while i < n_frames:
            m_val = float(midis[i])
            if not math.isfinite(m_val):
                i += 1
                continue
            start_f = i
            sorted_vals: list[float] = [m_val]
            conf_sum = float(confs[i])
            conf_count = 1
            i += 1
            while i < n_frames:
                cur_m = float(midis[i])
                if not math.isfinite(cur_m):
                    break
                mid_idx = conf_count >> 1
                if conf_count & 1:
                    med = sorted_vals[mid_idx]
                else:
                    med = 0.5 * (sorted_vals[mid_idx - 1] + sorted_vals[mid_idx])
                if abs(cur_m - med) > pitch_tol:
                    break
                bisect.insort(sorted_vals, cur_m)
                conf_sum += float(confs[i])
                conf_count += 1
                i += 1
            t0 = (start_f * hop) / float(sr)
            t1 = min(n / float(sr), ((i - 1) * hop + win) / float(sr))
            if t1 - t0 >= min_note:
                mid_idx = conf_count >> 1
                final_med = (
                    sorted_vals[mid_idx]
                    if (conf_count & 1)
                    else 0.5 * (sorted_vals[mid_idx - 1] + sorted_vals[mid_idx])
                )
                notes.append(
                    PitchNote(
                        start_sec=round(t0, 6),
                        end_sec=round(t1, 6),
                        detected_midi=round(final_med, 4),
                        confidence=round(conf_sum / float(conf_count), 4),
                    )
                )
        return cls(notes=notes, sample_rate=sr)

    def edit_note(self, index: int, **kwargs: Any) -> AudioPitchMap:
        """Return a new :class:`AudioPitchMap` with note ``index`` updated."""
        if index < 0 or index >= len(self.notes):
            raise LookupValidationError(
                f"AudioPitchMap note index {index} out of range (0..{len(self.notes) - 1})"
            )
        updated = list(self.notes)
        updated[index] = replace(updated[index], **kwargs)
        return AudioPitchMap(
            notes=updated, sample_rate=self.sample_rate, mode=self.mode
        )

    def quantize_pitch(
        self,
        *,
        scale_pitch_classes: Sequence[int] | None = None,
        amount: float = 1.0,
    ) -> AudioPitchMap:
        """Snap each note's pitch toward nearest chromatic or scale pitch by ``amount``."""
        amt = float(np.clip(amount, 0.0, 1.0))
        pcs = (
            sorted({int(p) % 12 for p in scale_pitch_classes})
            if scale_pitch_classes
            else None
        )
        out: list[PitchNote] = []
        for note in self.notes:
            cur = note.detected_midi + note.pitch_shift_semitones
            if pcs is None:
                target = round(cur)
            else:
                base_oct = math.floor(cur / 12.0)
                candidates = [
                    (base_oct + d) * 12 + pc for d in (-1, 0, 1) for pc in pcs
                ]
                target = min(candidates, key=lambda c: abs(c - cur))
            delta = (float(target) - cur) * amt
            out.append(
                replace(
                    note,
                    pitch_shift_semitones=note.pitch_shift_semitones + delta,
                )
            )
        return AudioPitchMap(notes=out, sample_rate=self.sample_rate, mode=self.mode)

    def _render_polyphonic(
        self,
        buf: AudioBuffer,
        *,
        high_quality: bool | None = None,
    ) -> AudioBuffer:
        """Stereo-coherent STFT soft harmonic-comb Wiener-masked polyphonic resynthesis."""
        from vibewhl.core.dsp import istft_f32, stft_f32
        from vibewhl.core.warp import pitch_shift_buffer, time_stretch_buffer

        sr = int(buf.sample_rate)
        n = buf.num_samples
        if n == 0 or not self.notes:
            return buf

        def _is_noop(pn: PitchNote) -> bool:
            return (
                not pn.muted
                and abs(pn.pitch_shift_semitones) < 1e-5
                and abs(pn.formant_shift_semitones) < 1e-5
                and abs(pn.gain_db) < 1e-5
                and abs(pn.time_offset_sec) < 1e-6
                and abs(pn.duration_scale - 1.0) < 1e-5
            )

        if all(_is_noop(pn) for pn in self.notes):
            return AudioBuffer(buf.data.copy(), sample_rate=sr)

        n_fft = min(4096, max(256, 1 << math.floor(math.log2(max(256, n)))))
        hop = max(64, n_fft // 8)
        spec, _ = stft_f32(
            buf.data.astype(np.float32, copy=False),
            n_fft=n_fft,
            hop=hop,
            chunk_frames=256,
            zero_pad=1,
            scipy_scaling=True,
            clamp_fft=False,
        )
        # spec has shape (2, n_frames, n_bins), complex64
        _, n_frames, n_bins = spec.shape
        times = np.arange(n_frames, dtype=np.float64) * (float(hop) / float(sr))
        df = float(sr) / float(n_fft)
        nyq = 0.5 * float(sr)

        # Accumulate power sums directly from 1-D harmonic comb vectors (~8 KiB/note)
        # without ever materializing full-clip 2-D power matrices per note.
        power_sum = np.full((n_frames, n_bins), np.float32(1e-4), dtype=np.float32)
        untouched_power = np.full(
            (n_frames, n_bins), np.float32(1e-4), dtype=np.float32
        )
        edited_entries: list[tuple[PitchNote, int, int, np.ndarray]] = []

        for pn in self.notes:
            f_start = int(np.searchsorted(times, pn.start_sec, side="left"))
            f_end = int(np.searchsorted(times, pn.end_sec, side="right"))
            f_start = max(0, min(n_frames, f_start))
            f_end = max(f_start, min(n_frames, f_end))
            if f_end <= f_start:
                continue
            f0 = 440.0 * (2.0 ** ((float(pn.detected_midi) - 69.0) / 12.0))
            comb_col = np.zeros(n_bins, dtype=np.float32)
            for h in range(1, 13):
                fh = f0 * h
                if fh >= nyq * 0.95:
                    break
                bc = fh / df
                sigma = max(1.0, 0.02 * fh / df)
                b0 = max(1, math.floor(bc - 3.0 * sigma))
                b1 = min(n_bins - 1, math.ceil(bc + 3.0 * sigma))
                lobe = np.exp(
                    -0.5 * ((np.arange(b0, b1 + 1, dtype=np.float64) - bc) / sigma) ** 2
                ).astype(np.float32)
                np.maximum(
                    comb_col[b0 : b1 + 1],
                    np.float32(1.0 / (h**0.6)) * lobe,
                    out=comb_col[b0 : b1 + 1],
                )
            power_sum[f_start:f_end, :] += comb_col[np.newaxis, :]
            if _is_noop(pn):
                untouched_power[f_start:f_end, :] += comb_col[np.newaxis, :]
            elif not pn.muted:
                edited_entries.append((pn, f_start, f_end, comb_col))

        # Reconstruct untouched residual + unedited notes in place per channel
        untouched_power /= power_sum
        out = np.zeros((2, n), dtype=np.float32)
        for ch in range(2):
            ch_masked = spec[ch] * untouched_power
            rec_ch = istft_f32(
                ch_masked,
                n_samples=n,
                fft=n_fft,
                hop=hop,
                chunk_frames=256,
                scipy_scaling=True,
                clamp_hop=False,
            )
            del ch_masked
            out[ch, :] = rec_ch[0, :n]
        del untouched_power

        # Windowed ISTFT only over each edited note's local span + COLA overlap padding
        pad_frames = max(2, n_fft // hop)
        for pn, f_start, f_end, comb_col in edited_entries:
            s0 = max(0, min(n, round(pn.start_sec * sr)))
            s1 = max(s0, min(n, round(pn.end_sec * sr)))
            if s1 <= s0:
                continue
            w_f0 = max(0, min(f_start, s0 // hop) - pad_frames)
            w_f1 = min(n_frames, max(f_end, (s1 + hop - 1) // hop + 1) + pad_frames)
            w_frames = w_f1 - w_f0
            if w_frames <= 0:
                continue

            m_local = np.zeros((w_frames, n_bins), dtype=np.float32)
            rel_f0 = f_start - w_f0
            rel_f1 = f_end - w_f0
            m_local[rel_f0:rel_f1, :] = (
                comb_col[np.newaxis, :] / power_sum[f_start:f_end, :]
            )

            z_local = spec[:, w_f0:w_f1, :] * m_local[np.newaxis, :, :]
            del m_local
            local_n = (w_frames - 1) * hop + n_fft
            v_local = istft_f32(
                z_local,
                n_samples=local_n,
                fft=n_fft,
                hop=hop,
                chunk_frames=256,
                scipy_scaling=True,
                clamp_hop=False,
            )
            del z_local

            base_sample = w_f0 * hop
            loc_s0 = max(0, s0 - base_sample)
            loc_s1 = min(v_local.shape[1], s1 - base_sample)
            if loc_s1 <= loc_s0:
                continue
            v_arr = v_local[:, loc_s0:loc_s1]
            expected_len = s1 - s0
            if v_arr.shape[1] < expected_len:
                v_arr = np.pad(v_arr, ((0, 0), (0, expected_len - v_arr.shape[1])))
            seg_buf = AudioBuffer(
                np.ascontiguousarray(v_arr, dtype=np.float32), sample_rate=sr
            )
            if (
                abs(pn.pitch_shift_semitones) >= 1e-5
                or abs(pn.formant_shift_semitones) >= 1e-5
            ):
                seg_buf = pitch_shift_buffer(
                    seg_buf,
                    semitones=float(pn.pitch_shift_semitones),
                    formant_shift=float(pn.formant_shift_semitones)
                    if abs(pn.formant_shift_semitones) >= 1e-5
                    else None,
                    high_quality=high_quality,
                )
            if abs(pn.duration_scale - 1.0) >= 1e-5:
                rate = 1.0 / max(0.25, min(4.0, float(pn.duration_scale)))
                seg_buf = time_stretch_buffer(
                    seg_buf, rate=rate, mode="tones", high_quality=high_quality
                )
            if abs(pn.gain_db) >= 1e-5:
                seg_buf = seg_buf.apply_gain_db(float(pn.gain_db))

            dst0 = s0 + round(pn.time_offset_sec * sr)
            seg_arr = seg_buf.data.astype(np.float32, copy=False)
            slen = seg_arr.shape[1]
            src_start = max(0, -dst0)
            out_start = max(0, dst0)
            count = min(slen - src_start, n - out_start)
            if count > 0:
                out[:, out_start : out_start + count] += seg_arr[
                    :, src_start : src_start + count
                ]

        return AudioBuffer(
            np.ascontiguousarray(out[:CHANNELS], dtype=np.float32), sample_rate=sr
        )

    def render(
        self,
        buf: AudioBuffer,
        *,
        high_quality: bool | None = None,
    ) -> AudioBuffer:
        """Non-destructively render pitch, formant, gain, and timing edits onto ``buf``."""
        validate_audio_buffer(buf, parameter="buf")
        if not self.notes or buf.num_samples == 0:
            return buf
        if self.mode == "polyphonic":
            return self._render_polyphonic(buf, high_quality=high_quality)
        from vibewhl.core.warp import (
            _pad_or_trim_array,
            _rubberband_process,
            pitch_shift_buffer,
            time_stretch_buffer,
        )

        sr = int(buf.sample_rate)
        n = buf.num_samples
        out = buf.data.astype(np.float64, copy=True)
        xfade = max(32, int(0.008 * sr))

        # Partition edited notes: non-overlapping in-place pitch-only notes go through
        # a single continuous Rubber Band R3 curve pass; timing/duration/formant/overlap
        # edits fall back cleanly to per-note processing.
        inplace_candidates: list[tuple[int, int, PitchNote]] = []
        fallback_notes: list[tuple[int, int, PitchNote]] = []

        for note in self.notes:
            s0 = max(0, min(n, round(note.start_sec * sr)))
            s1 = max(s0, min(n, round(note.end_sec * sr)))
            if s1 <= s0:
                continue
            if note.muted:
                fallback_notes.append((s0, s1, note))
                continue
            no_op = (
                abs(note.pitch_shift_semitones) < 1e-5
                and abs(note.formant_shift_semitones) < 1e-5
                and abs(note.gain_db) < 1e-5
                and abs(note.time_offset_sec) < 1e-6
                and abs(note.duration_scale - 1.0) < 1e-5
            )
            if no_op:
                continue
            is_inplace_pitch_only = (
                abs(note.time_offset_sec) < 1e-6
                and abs(note.duration_scale - 1.0) < 1e-5
                and abs(note.formant_shift_semitones) < 1e-5
                and abs(note.pitch_shift_semitones) >= 1e-5
            )
            if is_inplace_pitch_only:
                inplace_candidates.append((s0, s1, note))
            else:
                fallback_notes.append((s0, s1, note))

        inplace_notes: list[tuple[int, int, PitchNote]] = []
        if inplace_candidates:
            inplace_candidates.sort(key=lambda item: (item[0], item[1]))
            last_end = -1
            for s0, s1, note in inplace_candidates:
                if s0 < last_end:
                    fallback_notes.append((s0, s1, note))
                else:
                    inplace_notes.append((s0, s1, note))
                    last_end = s1

        if inplace_notes and n >= 256:
            curve = np.zeros(n, dtype=np.float64)
            for s0, s1, note in inplace_notes:
                curve[s0:s1] = float(note.pitch_shift_semitones)
            pad = min(n - 1, 2048)
            padded_data = np.pad(buf.data, ((0, 0), (pad, pad)), mode="reflect")
            padded_curve = np.pad(curve, (pad, pad), mode="edge")
            rb_out = _rubberband_process(
                padded_data,
                1.0,
                mode="complex",
                pitch_semitones=padded_curve,
                high_quality=high_quality,
            )
            if rb_out is not None:
                rb_trimmed = _pad_or_trim_array(rb_out[:, pad : pad + n], n)
                for s0, s1, note in inplace_notes:
                    seg_len = s1 - s0
                    seg = rb_trimmed[:, s0:s1].astype(np.float64, copy=True)
                    if abs(note.gain_db) >= 1e-5:
                        seg *= 10.0 ** (float(note.gain_db) / 20.0)
                    fade = min(xfade, seg_len // 2)
                    alpha = np.ones(seg_len, dtype=np.float64)
                    if fade > 0:
                        ramp = 0.5 - 0.5 * np.cos(
                            np.linspace(0.0, np.pi, fade, dtype=np.float64)
                        )
                        alpha[:fade] = ramp
                        alpha[-fade:] = ramp[::-1]
                    out[:, s0:s1] = (
                        out[:, s0:s1] * (1.0 - alpha[np.newaxis, :])
                        + seg * alpha[np.newaxis, :]
                    )
            else:
                fallback_notes.extend(inplace_notes)
        elif inplace_notes:
            fallback_notes.extend(inplace_notes)

        for s0, s1, note in fallback_notes:
            seg_len = s1 - s0
            if note.muted:
                out[:, s0:s1] = 0.0
                continue

            seg_buf = AudioBuffer(
                np.ascontiguousarray(buf.data[:, s0:s1], dtype=np.float32),
                sample_rate=sr,
            )
            if (
                abs(note.pitch_shift_semitones) >= 1e-5
                or abs(note.formant_shift_semitones) >= 1e-5
            ):
                seg_buf = pitch_shift_buffer(
                    seg_buf,
                    semitones=float(note.pitch_shift_semitones),
                    formant_shift=float(note.formant_shift_semitones)
                    if abs(note.formant_shift_semitones) >= 1e-5
                    else None,
                    high_quality=high_quality,
                )
            if abs(note.duration_scale - 1.0) >= 1e-5:
                rate = 1.0 / max(0.25, min(4.0, float(note.duration_scale)))
                seg_buf = time_stretch_buffer(
                    seg_buf, rate=rate, mode="tones", high_quality=high_quality
                )
            if abs(note.gain_db) >= 1e-5:
                seg_buf = seg_buf.apply_gain_db(float(note.gain_db))

            # Clear original span with short fade, then overlap-add edited note at target offset
            fade_clear = min(xfade, seg_len // 2)
            clear_mask = np.zeros(seg_len, dtype=np.float64)
            if fade_clear > 0:
                clear_mask[:fade_clear] = np.linspace(1.0, 0.0, fade_clear)
                clear_mask[-fade_clear:] = np.linspace(0.0, 1.0, fade_clear)
            out[:, s0:s1] *= clear_mask[np.newaxis, :]

            dst0 = s0 + round(note.time_offset_sec * sr)
            seg_arr = seg_buf.data.astype(np.float64, copy=True)
            slen = seg_arr.shape[1]
            fade_in = min(xfade, slen // 2)
            if fade_in > 0:
                ramp = np.linspace(0.0, 1.0, fade_in)
                seg_arr[:, :fade_in] *= ramp[np.newaxis, :]
                seg_arr[:, -fade_in:] *= ramp[::-1][np.newaxis, :]

            src_start = max(0, -dst0)
            out_start = max(0, dst0)
            count = min(slen - src_start, n - out_start)
            if count > 0:
                out[:, out_start : out_start + count] += seg_arr[
                    :, src_start : src_start + count
                ]

        return AudioBuffer(
            np.ascontiguousarray(out[:CHANNELS], dtype=np.float32), sample_rate=sr
        )

    def to_note_events(
        self,
        timeline: Timeline | None = None,
        *,
        bpm: float = 120.0,
        start_beat: float = 0.0,
    ) -> list[NoteEvent]:
        """Export pitch-map notes as MIDI :class:`NoteEvent` with :class:`NoteExpression`."""
        tl = timeline if timeline is not None else Timeline(bpm=float(bpm))
        events: list[NoteEvent] = []
        for note in self.notes:
            if note.muted:
                continue
            t0 = max(0.0, note.start_sec + note.time_offset_sec)
            t1 = max(t0 + 0.01, t0 + note.duration_sec * note.duration_scale)
            b0 = float(start_beat) + float(tl.seconds_to_beats(t0))
            b1 = float(start_beat) + float(tl.seconds_to_beats(t1))
            target = note.target_midi
            midi_int = int(np.clip(round(target), 0, 127))
            fine_semi = float(target - midi_int)
            fine_cents = round(fine_semi * 100.0, 4)
            expr = NoteExpression(pitch=[(0.0, fine_cents)])
            events.append(
                NoteEvent(
                    pitch=midi_int,
                    start_beat=round(b0, 6),
                    duration_beats=max(0.02, round(b1 - b0, 6)),
                    velocity=int(
                        np.clip(round(100.0 * (10.0 ** (note.gain_db / 40.0))), 1, 127)
                    ),
                    fine_pitch_cents=fine_cents,
                    expression=expr,
                )
            )
        return events

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate": int(self.sample_rate),
            "mode": str(self.mode),
            "notes": [n.to_dict() for n in self.notes],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AudioPitchMap:
        return cls(
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
            mode=str(data.get("mode", "monophonic")),  # type: ignore[arg-type]
            notes=[PitchNote.from_dict(n) for n in data.get("notes", ())],
        )


__all__ = ["AudioPitchMap", "PitchNote"]
