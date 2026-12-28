"""Mix reverse engineering inspired by arXiv:2509.15948 (Lee et al., Sony AI) + librosa analysis.

Implements:
- `analyze_reference_timbre`: librosa-backed HPSS, spectral centroid, chroma key center, and tempo profiler.
- Multi-Resolution STFT (MRSTFT) Mel-spectrogram loss across L/R, Mid, and Side channels
  (FFT sizes 512 / 1024 / 4096, hop = 1/4, 96 Mel bins, A-weighting optional).
- Differentiable-style audio processors with explicit dry/wet weight `w in [0, 1]`:
  `gain`, `stereo_imager`, `eq` (smooth zero-phase FIR via IFFT), and `reverb`.
- Fast proxy-window optimization + target STFT caching + hybrid iterative pruning (`tau`)
  with S/M stereo-width preservation so wide mixes do not collapse to mono.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import optimize, signal, sparse

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import normalize_stereo_array
from vibewhl.core.errors import ParameterValidationError

_DEFAULT_FFT_SIZES: tuple[int, ...] = (512, 1024, 4096)
_NOTE_NAMES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)
_FLOOR_DB: float = -120.0


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively sanitize floats/numpy scalars into finite JSON-safe values."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if np.isnan(val):
            return None
        if np.isposinf(val):
            return 1e9
        if np.isneginf(val):
            return _FLOOR_DB
        return val
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def analyze_reference_timbre(
    buf: AudioBuffer | np.ndarray, *, sample_rate: int = SAMPLE_RATE
) -> dict[str, Any]:
    """Profile a reference clip using shared pitch/key/tempo estimation and librosa HPSS.

    `librosa` is imported lazily inside this function to respect vibewhl's import-order
    guardrail (`dawdreamer` must be imported before `numba`/`librosa`).
    """
    import librosa

    from vibewhl.core.analysis import estimate_pitch_key_tempo

    data = normalize_stereo_array(buf, dtype=np.float32)
    if not np.all(np.isfinite(data)):
        raise ParameterValidationError(
            "Reference audio contains non-finite (NaN or Inf) samples.",
            parameter="buf",
            hint="Sanitize or replace non-finite samples before calling analyze_reference_timbre().",
        )
    if data.shape[1] == 0:
        return {
            "estimated_bpm": 0.0,
            "key_center_pc": _NOTE_NAMES[0],
            "musical_key": "C major",
            "f0_hz": None,
            "nearest_midi_note": None,
            "cents_deviation": None,
            "pitch_confidence": 0.0,
            "hp_ratio_db": 0.0,
            "spectral_centroid_hz": 0.0,
            "rolloff_85_hz": 0.0,
            "sm_db": 0.0,
        }
    mid = 0.5 * (data[0] + data[1])
    side = 0.5 * (data[0] - data[1])
    mono = mid

    # Shared full-clip pitch, key (with major/minor mode), and tempo estimation (no 12 s cap)
    pkt = estimate_pitch_key_tempo(mono, sample_rate=sample_rate)

    # Cap HPSS to 12 s for snappy harmonic/percussive separation; zero-pad very short clips
    max_n = min(mono.size, int(12 * sample_rate))
    seg = mono[:max_n]
    n_fft_feat = 2048
    if seg.size < n_fft_feat:
        seg_padded = np.pad(seg, (0, n_fft_feat - seg.size))
    else:
        seg_padded = seg
    try:
        from vibewhl.core._hpss import hpss_spectrogram_f32

        stft_mag = np.abs(librosa.stft(seg_padded, n_fft=n_fft_feat)).astype(
            np.float32, copy=False
        )
        s_harm, s_perc = hpss_spectrogram_f32(stft_mag)
        h_rms = float(np.sqrt(np.mean(s_harm.astype(np.float64) ** 2)) + 1e-12)
        p_rms = float(np.sqrt(np.mean(s_perc.astype(np.float64) ** 2)) + 1e-12)
        hp_ratio_db = float(20.0 * np.log10(h_rms / p_rms))

        cent = float(
            np.mean(
                librosa.feature.spectral_centroid(
                    S=stft_mag, sr=sample_rate, n_fft=n_fft_feat
                )
            )
        )
        rolloff = float(
            np.mean(
                librosa.feature.spectral_rolloff(
                    S=stft_mag, sr=sample_rate, n_fft=n_fft_feat, roll_percent=0.85
                )
            )
        )
    except ParameterValidationError:
        raise
    except Exception as exc:
        raise ParameterValidationError(
            f"Reference timbre analysis failed: {exc}",
            parameter="buf",
            hint="Ensure the input audio is finite and has a valid sample rate.",
        ) from exc
    sm_db = float(
        20.0
        * np.log10(
            (np.sqrt(np.mean(side**2)) + 1e-12) / (np.sqrt(np.mean(mid**2)) + 1e-12)
        )
    )

    return {
        "estimated_bpm": pkt["estimated_bpm"]
        if pkt["estimated_bpm"] is not None
        else 0.0,
        "key_center_pc": pkt["key_center_pc"] or _NOTE_NAMES[0],
        "musical_key": pkt["musical_key"],
        "f0_hz": pkt["f0_hz"],
        "nearest_midi_note": pkt["nearest_midi_note"],
        "cents_deviation": pkt["cents_deviation"],
        "pitch_confidence": pkt["pitch_confidence"],
        "hp_ratio_db": round(hp_ratio_db, 2),
        "spectral_centroid_hz": round(cent, 1),
        "rolloff_85_hz": round(rolloff, 1),
        "sm_db": round(sm_db, 2),
    }


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)


def _mel_filterbank(
    n_fft: int, n_mels: int = 96, f_min: float = 20.0, f_max: float | None = None
) -> np.ndarray:
    if f_max is None:
        f_max = SAMPLE_RATE * 0.48
    m_min = _hz_to_mel(np.array(f_min))
    m_max = _hz_to_mel(np.array(f_max))
    mel_pts = np.linspace(m_min, m_max, n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / SAMPLE_RATE).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = bins[m - 1], bins[m], bins[m + 1]
        if f_c > f_l:
            fb[m - 1, f_l:f_c] = (np.arange(f_l, f_c) - f_l) / float(f_c - f_l)
        if f_r > f_c:
            fb[m - 1, f_c:f_r] = (f_r - np.arange(f_c, f_r)) / float(f_r - f_c)
    return fb


def _a_weight_curve(freqs: np.ndarray) -> np.ndarray:
    """IEC 61672 A-weighting linear amplitude factor."""
    f2 = np.maximum(freqs, 1.0) ** 2
    num = (12194.0**2) * (f2**2)
    den = (
        (f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2)
    )
    a = num / np.maximum(den, 1e-18)
    f1k = 1000.0**2
    ref = ((12194.0**2) * (f1k**2)) / (
        (f1k + 20.6**2)
        * np.sqrt((f1k + 107.7**2) * (f1k + 737.9**2))
        * (f1k + 12194.0**2)
    )
    return a / ref


_FB_CACHE: dict[tuple[int, int, bool], sparse.csr_matrix] = {}
_SOS_LP_CACHE: dict[tuple[float, int], np.ndarray] = {}


def _get_mel_fb(n_fft: int, n_mels: int, a_weight: bool) -> sparse.csr_matrix:
    key = (n_fft, n_mels, a_weight)
    if key not in _FB_CACHE:
        fb = _mel_filterbank(n_fft, n_mels=n_mels)
        if a_weight:
            freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
            fb = fb * _a_weight_curve(freqs)[np.newaxis, :]
        _FB_CACHE[key] = sparse.csr_matrix(fb)
    return _FB_CACHE[key]


def _get_lowpass_sos(crossover_hz: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    key = (float(crossover_hz), int(sample_rate))
    if key not in _SOS_LP_CACHE:
        _SOS_LP_CACHE[key] = signal.butter(
            4, key[0], btype="lowpass", fs=key[1], output="sos"
        )
    return _SOS_LP_CACHE[key]


def _stft_complex(mono: np.ndarray, n_fft: int) -> np.ndarray:
    hop = max(1, n_fft // 4)
    x = mono.astype(np.float64, copy=False)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    _, _, zxx = signal.stft(
        x,
        fs=SAMPLE_RATE,
        nperseg=n_fft,
        noverlap=n_fft - hop,
    )
    return zxx


def _precompute_target_specs(
    target: np.ndarray,
    fft_sizes: Sequence[int],
    n_mels: int,
    a_weight: bool,
    eps: float = 1e-6,
) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray, float]]]:
    cache: dict[str, dict[int, tuple[np.ndarray, np.ndarray, float]]] = {
        "l": {},
        "r": {},
        "m": {},
        "s": {},
    }
    for n_fft in fft_sizes:
        fb = _get_mel_fb(n_fft, n_mels, a_weight)
        z_l = _stft_complex(target[0], n_fft)
        z_r = _stft_complex(target[1], n_fft)
        z_m = 0.5 * (z_l + z_r)
        z_s = 0.5 * (z_l - z_r)
        for ch_name, zxx in (("l", z_l), ("r", z_r), ("m", z_m), ("s", z_s)):
            yt = fb @ np.abs(zxx)
            cache[ch_name][n_fft] = (
                yt,
                np.log(yt + eps),
                float(np.linalg.norm(yt) + eps),
            )
    return cache


def _mrstft_from_lr_stfts(
    lr_stfts: Mapping[int, tuple[np.ndarray, np.ndarray]],
    tgt_cache: Mapping[str, Mapping[int, tuple[np.ndarray, np.ndarray, float]]],
    *,
    fft_sizes: Sequence[int],
    n_mels: int,
    a_weight: bool,
    alpha_lr: float = 0.5,
    alpha_m: float = 0.25,
    alpha_s: float = 0.25,
    eps: float = 1e-6,
) -> dict[str, float]:
    n_res = max(1, len(fft_sizes))
    tot_l = 0.0
    tot_r = 0.0
    tot_m = 0.0
    tot_s = 0.0
    for n_fft in fft_sizes:
        fb = _get_mel_fb(n_fft, n_mels, a_weight)
        z_l, z_r = lr_stfts[n_fft]
        z_m2 = z_l + z_r
        z_s2 = z_l - z_r
        for ch_name, zxx, scale in (
            ("l", z_l, 1.0),
            ("r", z_r, 1.0),
            ("m", z_m2, 0.5),
            ("s", z_s2, 0.5),
        ):
            yp = fb @ np.abs(zxx)
            if scale != 1.0:
                yp *= scale
            yt, log_yt, norm_yt = tgt_cache[ch_name][n_fft]
            min_t = min(yp.shape[1], yt.shape[1])
            yp_s = yp[:, :min_t]
            yt_s = yt[:, :min_t]
            sc = float(np.linalg.norm(yt_s - yp_s) / norm_yt)
            yp_s += eps
            np.log(yp_s, out=yp_s)
            np.subtract(log_yt[:, :min_t], yp_s, out=yp_s)
            np.abs(yp_s, out=yp_s)
            log_l1 = float(np.mean(yp_s))
            val = log_l1 + sc
            if ch_name == "l":
                tot_l += val
            elif ch_name == "r":
                tot_r += val
            elif ch_name == "m":
                tot_m += val
            else:
                tot_s += val
    l_l = tot_l / n_res
    l_r = tot_r / n_res
    l_lr = 0.5 * (l_l + l_r)
    l_m = tot_m / n_res
    l_s = tot_s / n_res
    total = alpha_lr * l_lr + alpha_m * l_m + alpha_s * l_s
    return {
        "total": float(total),
        "l_lr": float(l_lr),
        "l_m": float(l_m),
        "l_s": float(l_s),
    }


def _mrstft_from_cache(
    pred: np.ndarray,
    tgt_cache: dict[str, dict[int, tuple[np.ndarray, np.ndarray, float]]],
    *,
    fft_sizes: Sequence[int],
    n_mels: int,
    a_weight: bool,
    alpha_lr: float = 0.5,
    alpha_m: float = 0.25,
    alpha_s: float = 0.25,
) -> dict[str, float]:
    lr_stfts = {
        n_fft: (_stft_complex(pred[0], n_fft), _stft_complex(pred[1], n_fft))
        for n_fft in fft_sizes
    }
    return _mrstft_from_lr_stfts(
        lr_stfts,
        tgt_cache,
        fft_sizes=fft_sizes,
        n_mels=n_mels,
        a_weight=a_weight,
        alpha_lr=alpha_lr,
        alpha_m=alpha_m,
        alpha_s=alpha_s,
    )


def _finite_float(val: float, default: float = 0.0) -> float:
    f = float(val)
    return f if bool(np.isfinite(f)) else default


def mrstft_mel_loss(
    pred: AudioBuffer | np.ndarray,
    target: AudioBuffer | np.ndarray,
    *,
    fft_sizes: Sequence[int] = _DEFAULT_FFT_SIZES,
    n_mels: int = 96,
    a_weight: bool = True,
    alpha_lr: float = 0.5,
    alpha_m: float = 0.25,
    alpha_s: float = 0.25,
) -> dict[str, float]:
    """Compute paper Eq. (20-21) A-weighted MRSTFT Mel loss across L/R, Mid, and Side."""
    if int(n_mels) < 1:
        raise ParameterValidationError(
            f"n_mels must be >= 1, got {n_mels}",
            parameter="n_mels",
            value=n_mels,
        )
    for _name, _val in (
        ("alpha_lr", alpha_lr),
        ("alpha_m", alpha_m),
        ("alpha_s", alpha_s),
    ):
        if not math.isfinite(float(_val)) or float(_val) < 0.0:
            raise ParameterValidationError(
                f"{_name} must be finite and >= 0, got {_val}",
                parameter=_name,
                value=_val,
            )
    p = normalize_stereo_array(pred, dtype=np.float32)
    t = normalize_stereo_array(target, dtype=np.float32)
    n = min(p.shape[1], t.shape[1])
    if n < 64:
        return {"total": 0.0, "l_lr": 0.0, "l_m": 0.0, "l_s": 0.0}
    p = np.nan_to_num(
        p[:, :n].astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0
    )
    t = np.nan_to_num(
        t[:, :n].astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0
    )
    cache = _precompute_target_specs(t, fft_sizes, n_mels, a_weight)
    raw = _mrstft_from_cache(
        p,
        cache,
        fft_sizes=fft_sizes,
        n_mels=n_mels,
        a_weight=a_weight,
        alpha_lr=alpha_lr,
        alpha_m=alpha_m,
        alpha_s=alpha_s,
    )
    return {k: _finite_float(v) for k, v in raw.items()}


def stereo_metrics(buf: AudioBuffer | np.ndarray) -> dict[str, float]:
    """Compute Side/Mid ratio (dB), phase correlation, sub (<120Hz) correlation, and centroid (Hz)."""
    data = normalize_stereo_array(buf, dtype=np.float64)
    if data.shape[1] == 0:
        return {
            "sm_db": 0.0,
            "phase_corr": 0.0,
            "sub_corr": 0.0,
            "centroid_hz": 0.0,
        }
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    left, right = data[0], data[1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    mid_rms = float(np.sqrt(np.mean(mid**2)))
    side_rms = float(np.sqrt(np.mean(side**2)))
    sm_db = float(20.0 * np.log10((side_rms + 1e-12) / (mid_rms + 1e-12)))

    denom = float(np.linalg.norm(left) * np.linalg.norm(right)) + 1e-18
    corr = float(np.dot(left, right) / denom)

    sos_sub = _get_lowpass_sos(120.0, SAMPLE_RATE)
    sl = signal.sosfilt(sos_sub, left)
    sr_ = signal.sosfilt(sos_sub, right)
    sub_corr = float(
        np.dot(sl, sr_) / (float(np.linalg.norm(sl) * np.linalg.norm(sr_)) + 1e-18)
    )

    mag = np.abs(np.fft.rfft(mid * np.hanning(mid.size)))
    freqs = np.fft.rfftfreq(mid.size, 1.0 / SAMPLE_RATE)
    centroid_hz = float(np.sum(freqs * mag) / (np.sum(mag) + 1e-18))
    return {
        "sm_db": _finite_float(sm_db),
        "phase_corr": _finite_float(corr),
        "sub_corr": _finite_float(sub_corr),
        "centroid_hz": _finite_float(centroid_hz),
    }


@dataclass
class ProcessorNode:
    """Single node in a reverse-engineered mixing graph (arXiv:2509.15948 Sec. 2)."""

    track: str
    proc_type: str  # "gain" | "stereo_imager" | "eq" | "reverb"
    params: dict[str, Any] = field(default_factory=dict)
    wet: float = 1.0
    active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "proc_type": self.proc_type,
            "params": self.params,
            "wet": round(float(self.wet), 4),
            "active": bool(self.active),
        }


@dataclass
class ReverseEngineerResult:
    """Result of `reverse_engineer_mix` with pruned graph and paper metrics."""

    nodes: list[ProcessorNode]
    mix: AudioBuffer
    base_loss: dict[str, float]
    full_loss: dict[str, float]
    pruned_loss: dict[str, float]
    pruning_ratio: float
    target_metrics: dict[str, float]
    mix_metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary dictionary without raw PCM sample arrays."""
        active_count = sum(1 for n in self.nodes if n.active)
        payload: dict[str, Any] = {
            "nodes": [n.to_dict() for n in self.nodes],
            "active_node_count": active_count,
            "total_node_count": len(self.nodes),
            "base_loss": dict(self.base_loss),
            "full_loss": dict(self.full_loss),
            "pruned_loss": dict(self.pruned_loss),
            "pruning_ratio": float(self.pruning_ratio),
            "target_metrics": dict(self.target_metrics),
            "mix_metrics": dict(self.mix_metrics),
            "mix_num_samples": int(self.mix.num_samples),
            "mix_sample_rate": int(self.mix.sample_rate),
            "mix_duration_seconds": round(float(self.mix.duration_seconds), 6),
        }
        return _sanitize_json_value(payload)

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize this result to a finite, pretty-printed JSON string."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def summary_text(self) -> str:
        active = [n for n in self.nodes if n.active]
        lines = [
            f"Reverse-Engineered Mix Graph (active={len(active)}/{len(self.nodes)}, pruned={self.pruning_ratio * 100:.1f}%)",
            (
                f"  MRSTFT: base={self.base_loss['total']:.4f} -> full={self.full_loss['total']:.4f} "
                f"-> pruned={self.pruned_loss['total']:.4f} "
                f"(LR={self.pruned_loss['l_lr']:.4f}, M={self.pruned_loss['l_m']:.4f}, S={self.pruned_loss['l_s']:.4f})"
            ),
            (
                f"  Stereo: S/M={self.mix_metrics['sm_db']:+.2f} dB (target {self.target_metrics['sm_db']:+.2f} dB) | "
                f"SubCorr={self.mix_metrics['sub_corr']:+.3f} | Centroid={self.mix_metrics['centroid_hz']:.0f} Hz "
                f"(target {self.target_metrics['centroid_hz']:.0f} Hz)"
            ),
        ]
        for n in active:
            lines.append(f"  [{n.track}] {n.proc_type} (wet={n.wet:.2f}) {n.params}")
        return "\n".join(lines)


def _apply_stereo_imager(data: np.ndarray, width: float) -> np.ndarray:
    mid = 0.5 * (data[0] + data[1])
    side = 0.5 * (data[0] - data[1]) * float(width)
    return np.vstack([mid + side, mid - side])


def _apply_zero_phase_eq(
    data: np.ndarray, band_gains_db: Sequence[float], edges_hz: Sequence[float]
) -> np.ndarray:
    """Apply smooth zero-phase FIR EQ inspired by paper Eq. (7)."""
    n = data.shape[1]
    n_fft = 1 << int(np.ceil(np.log2(max(2048, n))))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
    log_f = np.log2(np.maximum(freqs, 10.0))
    centers = [
        float(np.sqrt(edges_hz[i] * edges_hz[i + 1])) for i in range(len(edges_hz) - 1)
    ]
    log_c = np.log2(np.asarray(centers, dtype=np.float64))
    db = np.interp(
        log_f,
        log_c,
        np.asarray(band_gains_db, dtype=np.float64),
        left=float(band_gains_db[0]),
        right=float(band_gains_db[-1]),
    )
    gain = np.power(10.0, np.clip(db, -18.0, 14.0) / 20.0)
    out_l = np.fft.irfft(np.fft.rfft(data[0], n=n_fft) * gain, n=n_fft)[:n]
    out_r = np.fft.irfft(np.fft.rfft(data[1], n=n_fft) * gain, n=n_fft)[:n]
    return np.vstack([out_l, out_r])


def _apply_node(data: np.ndarray, node: ProcessorNode) -> np.ndarray:
    if not node.active or node.wet <= 1e-4:
        return data
    if node.proc_type == "gain":
        g = float(10.0 ** (float(node.params.get("gain_db", 0.0)) / 20.0))
        proc = data * g
    elif node.proc_type == "stereo_imager":
        proc = _apply_stereo_imager(data, float(node.params.get("width", 1.0)))
    elif node.proc_type == "eq":
        proc = _apply_zero_phase_eq(
            data, node.params["gains_db"], node.params["edges_hz"]
        )
    elif node.proc_type == "reverb":
        d_ms = float(node.params.get("delay_ms", 23.0))
        decay = float(np.clip(node.params.get("decay", 0.35), 0.0, 0.85))
        d_l = max(1, round(d_ms * 1e-3 * SAMPLE_RATE))
        d_r = max(1, round(d_ms * 1.13 * 1e-3 * SAMPLE_RATE))
        proc = np.zeros_like(data)
        for ch, d in ((0, d_l), (1, d_r)):
            if d < data.shape[1]:
                proc[ch, d:] = data[ch, :-d] * decay
            if 2 * d < data.shape[1]:
                proc[ch, 2 * d :] += data[1 - ch, : -2 * d] * (decay * 0.55)
    else:
        return data
    w = float(np.clip(node.wet, 0.0, 1.0))
    return (1.0 - w) * data + w * proc


def _apply_master_nodes(
    mix: np.ndarray,
    master_nodes: Sequence[ProcessorNode],
    master_width_sub_safe: bool = True,
) -> np.ndarray:
    out = mix
    for node in master_nodes:
        if node.proc_type == "stereo_imager" and master_width_sub_safe and node.active:
            crossover_hz = float(node.params.get("crossover_hz", 180.0))
            sos_lp = _get_lowpass_sos(crossover_hz, SAMPLE_RATE)
            low = signal.sosfiltfilt(sos_lp, out, axis=1)
            high = out - low
            high = _apply_node(high, node)
            out = low + high
        else:
            out = _apply_node(out, node)
    return out


class _IncrementalGraphState:
    """Tracks per-stem processed buffers and their sum for incremental graph evaluation."""

    def __init__(
        self,
        stems: Mapping[str, np.ndarray],
        nodes: Sequence[ProcessorNode],
        master_width_sub_safe: bool = True,
    ) -> None:
        self.stems = stems
        self.master_width_sub_safe = master_width_sub_safe
        self.stem_nodes: dict[str, list[ProcessorNode]] = {name: [] for name in stems}
        self.master_nodes: list[ProcessorNode] = []
        for node in nodes:
            if node.track == "master":
                self.master_nodes.append(node)
            elif node.track in self.stem_nodes:
                self.stem_nodes[node.track].append(node)

        n = next(iter(stems.values())).shape[1]
        self.stem_outputs: dict[str, np.ndarray] = {}
        self.pre_master_sum = np.zeros((2, n), dtype=np.float64)
        for name in stems:
            out = self._render_stem(name)
            self.stem_outputs[name] = out
            self.pre_master_sum += out

    def _render_stem(self, track: str) -> np.ndarray:
        cur = self.stems[track]
        for node in self.stem_nodes[track]:
            cur = _apply_node(cur, node)
        return cur

    def eval_current(self, *, exclude: ProcessorNode | None = None) -> np.ndarray:
        m_nodes = (
            self.master_nodes
            if exclude is None
            else [n for n in self.master_nodes if n is not exclude]
        )
        return _apply_master_nodes(
            self.pre_master_sum, m_nodes, self.master_width_sub_safe
        )

    def preview_stem(self, track: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        new_stem_out = self._render_stem(track)
        cand_pre_master = self.pre_master_sum + (
            new_stem_out - self.stem_outputs[track]
        )
        cand_mix = _apply_master_nodes(
            cand_pre_master, self.master_nodes, self.master_width_sub_safe
        )
        return new_stem_out, cand_pre_master, cand_mix

    def commit_stem(
        self, track: str, new_stem_out: np.ndarray, new_pre_master: np.ndarray
    ) -> None:
        self.stem_outputs[track] = new_stem_out
        self.pre_master_sum = new_pre_master


def _eval_graph(
    stems: Mapping[str, np.ndarray],
    nodes: Sequence[ProcessorNode],
    master_width_sub_safe: bool = True,
) -> np.ndarray:
    names = list(stems)
    n = next(iter(stems.values())).shape[1]
    mix = np.zeros((2, n), dtype=np.float64)
    for name in names:
        cur = stems[name].copy()
        for node in nodes:
            if node.track == name:
                cur = _apply_node(cur, node)
        mix += cur
    master_nodes = [node for node in nodes if node.track == "master"]
    return _apply_master_nodes(
        mix, master_nodes, master_width_sub_safe=master_width_sub_safe
    )


def reverse_engineer_mix(
    stems: Mapping[str, AudioBuffer],
    target: AudioBuffer,
    *,
    tolerance: float = 0.01,
    eq_edges_hz: Sequence[float] = (
        25,
        40,
        63,
        100,
        160,
        250,
        400,
        630,
        1000,
        1600,
        2500,
        4000,
        6300,
        10000,
        16000,
    ),
    optimize_eq: bool = True,
    fft_sizes: Sequence[int] = (512, 1024, 2048),
    sm_penalty_weight: float = 0.05,
    max_opt_seconds: float = 2.5,
) -> ReverseEngineerResult:
    """Estimate & iteratively prune a mixing graph matching `stems` to `target` (arXiv:2509.15948)."""
    if not isinstance(stems, Mapping) or not stems:
        raise ParameterValidationError(
            "stems must be a non-empty mapping of stem names to AudioBuffers.",
            parameter="stems",
        )
    if not math.isfinite(float(tolerance)) or float(tolerance) < 0.0:
        raise ParameterValidationError(
            f"tolerance must be finite and >= 0, got {tolerance}",
            parameter="tolerance",
            value=tolerance,
        )
    if not math.isfinite(float(sm_penalty_weight)) or float(sm_penalty_weight) < 0.0:
        raise ParameterValidationError(
            f"sm_penalty_weight must be finite and >= 0, got {sm_penalty_weight}",
            parameter="sm_penalty_weight",
            value=sm_penalty_weight,
        )
    if not math.isfinite(float(max_opt_seconds)) or float(max_opt_seconds) <= 0.0:
        raise ParameterValidationError(
            f"max_opt_seconds must be finite and > 0, got {max_opt_seconds}",
            parameter="max_opt_seconds",
            value=max_opt_seconds,
        )

    tgt_full = normalize_stereo_array(target, dtype=np.float64)
    stems_norm = {
        k: normalize_stereo_array(v, dtype=np.float64) for k, v in stems.items()
    }
    n_samples = min(tgt_full.shape[1], *(s.shape[1] for s in stems_norm.values()))
    if n_samples == 0:
        neutral_loss = {"total": 0.0, "l_lr": 0.0, "l_m": 0.0, "l_s": 0.0}
        neutral_metrics = {
            "sm_db": 0.0,
            "phase_corr": 0.0,
            "sub_corr": 0.0,
            "centroid_hz": 0.0,
        }
        return ReverseEngineerResult(
            nodes=[],
            mix=AudioBuffer.silence(0),
            base_loss=dict(neutral_loss),
            full_loss=dict(neutral_loss),
            pruned_loss=dict(neutral_loss),
            pruning_ratio=0.0,
            target_metrics=dict(neutral_metrics),
            mix_metrics=dict(neutral_metrics),
        )
    tgt = tgt_full[:, :n_samples]
    stem_arrs = {k: v[:, :n_samples] for k, v in stems_norm.items()}
    names = list(stem_arrs)

    # Precompute target STFT spectra once for fast evaluation.
    full_tgt_cache = _precompute_target_specs(tgt, fft_sizes, 96, True)
    base_mix = np.sum(np.stack(list(stem_arrs.values()), axis=0), axis=0)
    base_loss = _mrstft_from_cache(
        base_mix, full_tgt_cache, fft_sizes=fft_sizes, n_mels=96, a_weight=True
    )
    tgt_metrics = stereo_metrics(tgt)
    target_sm = tgt_metrics["sm_db"]

    # Fast proxy window for gain optimization (massive speedup on many-stem mixes).
    opt_n = min(n_samples, max(2048, round(max_opt_seconds * SAMPLE_RATE)))
    opt_fft = (512, 1024)
    opt_stems = {k: v[:, :opt_n] for k, v in stem_arrs.items()}
    opt_tgt_cache = _precompute_target_specs(tgt[:, :opt_n], opt_fft, 64, True)

    # 1. Initialize full console nodes.
    nodes: list[ProcessorNode] = []
    for name in names:
        nodes.append(
            ProcessorNode(
                track=name, proc_type="gain", params={"gain_db": 0.0}, wet=1.0
            )
        )
        nodes.append(
            ProcessorNode(
                track=name, proc_type="stereo_imager", params={"width": 1.0}, wet=0.0
            )
        )
        nodes.append(
            ProcessorNode(
                track=name,
                proc_type="reverb",
                params={"delay_ms": 24.0, "decay": 0.35},
                wet=0.0,
            )
        )
    master_imager = ProcessorNode(
        track="master",
        proc_type="stereo_imager",
        params={"width": 1.0, "crossover_hz": 180.0},
        wet=1.0,
    )
    nodes.append(master_imager)
    master_eq = ProcessorNode(
        track="master",
        proc_type="eq",
        params={
            "edges_hz": list(eq_edges_hz),
            "gains_db": [0.0] * (len(eq_edges_hz) - 1),
        },
        wet=1.0,
        active=optimize_eq,
    )
    nodes.append(master_eq)

    def _loss_full(mix_arr: np.ndarray) -> float:
        return _mrstft_from_cache(
            mix_arr, full_tgt_cache, fft_sizes=fft_sizes, n_mels=96, a_weight=True
        )["total"]

    def _prune_loss_fn(mix_arr: np.ndarray) -> float:
        mr = _loss_full(mix_arr)
        if sm_penalty_weight <= 0.0 or target_sm <= -45.0:
            return mr
        sm_err = abs(stereo_metrics(mix_arr)["sm_db"] - target_sm)
        return mr + sm_penalty_weight * sm_err

    # 2. Fast gain optimization via bounded Nelder-Mead on proxy window.
    gain_nodes = [n for n in nodes if n.proc_type == "gain"]
    raw_opt_stack = np.stack([opt_stems[n.track] for n in gain_nodes], axis=0)

    # RMS-match initial sum to target so optimization starts in the right loudness regime.
    raw_sum_rms = float(np.sqrt(np.mean(np.sum(raw_opt_stack, axis=0) ** 2)) + 1e-12)
    tgt_rms = float(np.sqrt(np.mean(tgt[:, :opt_n] ** 2)) + 1e-12)
    init_db = float(np.clip(20.0 * np.log10(tgt_rms / raw_sum_rms), -14.0, 8.0))

    # Precompute short-time RMS envelope of target proxy window to reward groove/transient alignment.
    tgt_mid_opt = 0.5 * (tgt[0, :opt_n] + tgt[1, :opt_n])
    env_step = max(64, round(0.02 * SAMPLE_RATE))
    n_env = opt_n // env_step
    if n_env > 0:
        tgt_env = np.sqrt(
            np.mean(
                tgt_mid_opt[: n_env * env_step].reshape(n_env, env_step) ** 2, axis=1
            )
            + 1e-12
        )
        tgt_env_z = (tgt_env - float(np.mean(tgt_env))) / (
            float(np.std(tgt_env)) + 1e-9
        )
    else:
        tgt_env_z = np.zeros(0, dtype=np.float64)

    # Precompute per-stem proxy STFTs (L/R) as contiguous float64-viewed 2D matrices so _gain_obj
    # computes weighted sums via fast BLAS dgemv with zero signal.stft calls.
    opt_stem_stfts_l: dict[int, np.ndarray] = {}
    opt_stem_stfts_r: dict[int, np.ndarray] = {}
    opt_stft_shapes: dict[int, tuple[int, int]] = {}
    k_stems = len(gain_nodes)
    for n_fft in opt_fft:
        stack_l = np.ascontiguousarray(
            np.stack(
                [_stft_complex(opt_stems[gn.track][0], n_fft) for gn in gain_nodes],
                axis=0,
            ),
            dtype=np.complex128,
        )
        stack_r = np.ascontiguousarray(
            np.stack(
                [_stft_complex(opt_stems[gn.track][1], n_fft) for gn in gain_nodes],
                axis=0,
            ),
            dtype=np.complex128,
        )
        opt_stft_shapes[n_fft] = (stack_l.shape[1], stack_l.shape[2])
        opt_stem_stfts_l[n_fft] = stack_l.reshape(k_stems, -1).view(np.float64)
        opt_stem_stfts_r[n_fft] = stack_r.reshape(k_stems, -1).view(np.float64)
    raw_opt_mid_env = np.ascontiguousarray(
        0.5
        * (
            raw_opt_stack[:, 0, : n_env * env_step]
            + raw_opt_stack[:, 1, : n_env * env_step]
        ),
        dtype=np.float64,
    )

    def _gain_obj(gains_db: np.ndarray) -> float:
        g_lin = np.power(10.0, np.clip(gains_db, -14.0, 3.0) / 20.0)
        lr_stfts = {
            n_fft: (
                (g_lin @ opt_stem_stfts_l[n_fft])
                .view(np.complex128)
                .reshape(opt_stft_shapes[n_fft]),
                (g_lin @ opt_stem_stfts_r[n_fft])
                .view(np.complex128)
                .reshape(opt_stft_shapes[n_fft]),
            )
            for n_fft in opt_fft
        }
        mr = _mrstft_from_lr_stfts(
            lr_stfts, opt_tgt_cache, fft_sizes=opt_fft, n_mels=64, a_weight=True
        )["total"]
        if n_env > 0:
            m_mid = g_lin @ raw_opt_mid_env
            m_env = np.sqrt(
                np.mean(m_mid.reshape(n_env, env_step) ** 2, axis=1) + 1e-12
            )
            m_env_z = (m_env - float(np.mean(m_env))) / (float(np.std(m_env)) + 1e-9)
            env_corr = float(np.mean(tgt_env_z * m_env_z))
        else:
            env_corr = 1.0
        # Penalize collapsing groove correlation (keeps drums/staccato bounce upfront!)
        return mr + 0.35 * (1.0 - env_corr)

    res_g = optimize.minimize(
        _gain_obj,
        x0=np.full(len(gain_nodes), init_db),
        method="Nelder-Mead",
        options={"maxfev": 220, "xatol": 0.2, "fatol": 5e-3},
    )
    for gn, g in zip(gain_nodes, res_g.x, strict=True):
        gn.params["gain_db"] = float(round(float(np.clip(g, -14.0, 3.0)), 2))

    # Incremental graph state caches per-stem processed buffers and their sum across EQ, greedy, and pruning steps.
    graph_state = _IncrementalGraphState(stem_arrs, nodes)

    # Fine-tune master zero-phase EQ directly in band-power dB space (like-for-like units).
    if optimize_eq:
        pre_eq_mix = graph_state.eval_current(exclude=master_eq)
        n_fft = 1 << int(np.ceil(np.log2(max(2048, n_samples))))
        freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
        p_cur = np.abs(np.fft.rfft(0.5 * (pre_eq_mix[0] + pre_eq_mix[1]), n=n_fft)) ** 2
        p_tgt = np.abs(np.fft.rfft(0.5 * (tgt[0] + tgt[1]), n=n_fft)) ** 2
        tot_cur = float(np.sum(p_cur)) + 1e-18
        tot_tgt = float(np.sum(p_tgt)) + 1e-18
        gains_db: list[float] = []
        for i in range(len(eq_edges_hz) - 1):
            m = (freqs >= eq_edges_hz[i]) & (freqs < eq_edges_hz[i + 1])
            c_db = 10.0 * np.log10(float(np.sum(p_cur[m])) / tot_cur + 1e-12)
            t_db = 10.0 * np.log10(float(np.sum(p_tgt[m])) / tot_tgt + 1e-12)
            gains_db.append(round(float(np.clip(t_db - c_db, -14.0, 12.0)), 2))
        master_eq.params["gains_db"] = gains_db

    # Quick greedy check on per-stem stereo imager & reverb (updating only the candidate stem's buffer).
    cur_best = _loss_full(graph_state.eval_current())
    for node in nodes:
        if (
            node.track == "master"
            or node.proc_type not in ("stereo_imager", "reverb")
            or (node.track == "sub" and node.proc_type in ("reverb", "stereo_imager"))
        ):
            continue
        if node.proc_type == "stereo_imager":
            node.params["width"] = 1.65
            node.wet = 0.5
        else:
            node.wet = 0.22
        new_stem_out, cand_pre_master, cand_mix = graph_state.preview_stem(node.track)
        cand_loss = _loss_full(cand_mix)
        if cand_loss < cur_best - 1e-3:
            cur_best = cand_loss
            graph_state.commit_stem(node.track, new_stem_out, cand_pre_master)
        else:
            node.wet = 0.0

    # Match master stereo width (>180 Hz) carefully via bounded grid search using combined loss + S/M target.
    cur_mix = graph_state.eval_current()
    cur_sm = stereo_metrics(cur_mix)["sm_db"]
    if target_sm > -45.0 and cur_sm > -55.0:
        w_est = float(np.clip(10.0 ** ((target_sm - cur_sm) / 20.0), 0.4, 2.6))
        master_imager.params["width"] = round(w_est, 3)
        cand_w_loss = _prune_loss_fn(graph_state.eval_current())
        if cand_w_loss > _prune_loss_fn(cur_mix) + 0.05:
            # Blend halfway if full analytic width hurts MRSTFT too much
            master_imager.params["width"] = round(0.5 * (1.0 + w_est), 3)

    full_mix = graph_state.eval_current()
    full_loss = _mrstft_from_cache(
        full_mix, full_tgt_cache, fft_sizes=fft_sizes, n_mels=96, a_weight=True
    )

    # 3. Hybrid Iterative Pruning (never prune `gain` staging; protect `master` EQ/imager via combined loss).
    l_min = _prune_loss_fn(full_mix)
    candidates = sorted([nd for nd in nodes if nd.active], key=lambda nd: nd.wet)
    for node in candidates:
        if node.wet <= 1e-4:
            node.active = False
            continue
        if node.proc_type == "gain" and node.track != "master":
            continue
        node.active = False
        if node.track == "master":
            cand_mix = graph_state.eval_current()
            cand_loss = _prune_loss_fn(cand_mix)
            if cand_loss <= l_min + tolerance:
                l_min = min(l_min, cand_loss)
            else:
                node.active = True
        else:
            new_stem_out, cand_pre_master, cand_mix = graph_state.preview_stem(
                node.track
            )
            cand_loss = _prune_loss_fn(cand_mix)
            if cand_loss <= l_min + tolerance:
                l_min = min(l_min, cand_loss)
                graph_state.commit_stem(node.track, new_stem_out, cand_pre_master)
            else:
                node.active = True

    pruned_mix = graph_state.eval_current()
    pruned_loss = _mrstft_from_cache(
        pruned_mix, full_tgt_cache, fft_sizes=fft_sizes, n_mels=96, a_weight=True
    )
    pruned_count = sum(1 for nd in nodes if not nd.active)
    pruning_ratio = float(pruned_count) / float(len(nodes))

    out_buf = AudioBuffer(np.clip(pruned_mix, -1.0, 1.0).astype(np.float32))
    return ReverseEngineerResult(
        nodes=nodes,
        mix=out_buf,
        base_loss=base_loss,
        full_loss=full_loss,
        pruned_loss=pruned_loss,
        pruning_ratio=pruning_ratio,
        target_metrics=tgt_metrics,
        mix_metrics=stereo_metrics(out_buf),
    )
