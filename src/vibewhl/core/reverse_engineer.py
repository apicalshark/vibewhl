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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import optimize, signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

_DEFAULT_FFT_SIZES: tuple[int, ...] = (512, 1024, 4096)
_NOTE_NAMES: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def analyze_reference_timbre(buf: AudioBuffer | np.ndarray, *, sample_rate: int = SAMPLE_RATE) -> dict[str, Any]:
    """Profile a reference clip using librosa (HPSS ratio, centroid, chroma, estimated BPM).

    `librosa` is imported lazily inside this function to respect vibewhl's import-order
    guardrail (`dawdreamer` must be imported before `numba`/`librosa`).
    """
    # ADR 0005: Import dawdreamer before librosa/numba to prevent Linux LLVM SIGSEGV.
    import dawdreamer as _dawdreamer  # noqa: F401
    import librosa

    data = (buf.data if isinstance(buf, AudioBuffer) else np.asarray(buf, dtype=np.float32)).astype(np.float32, copy=False)
    if data.ndim == 1:
        mono = data
        mid, side = mono, np.zeros_like(mono)
    else:
        mid = 0.5 * (data[0] + data[1])
        side = 0.5 * (data[0] - data[1])
        mono = mid

    # Cap HPSS/beat analysis to 12 s for snappy execution
    max_n = min(mono.size, int(12 * sample_rate))
    seg = mono[:max_n]
    y_h, y_p = librosa.effects.hpss(seg)
    h_rms = float(np.sqrt(np.mean(y_h**2)) + 1e-12)
    p_rms = float(np.sqrt(np.mean(y_p**2)) + 1e-12)
    hp_ratio_db = float(20.0 * np.log10(h_rms / p_rms))

    cent = float(np.mean(librosa.feature.spectral_centroid(y=seg, sr=sample_rate)))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=seg, sr=sample_rate, roll_percent=0.85)))
    chroma = np.mean(librosa.feature.chroma_stft(y=y_h, sr=sample_rate), axis=1)
    top_idx = int(np.argmax(chroma))
    tempo, _ = librosa.beat.beat_track(y=seg, sr=sample_rate)
    bpm_est = float(np.asarray(tempo).reshape(-1)[0])

    sm_db = float(20.0 * np.log10((np.sqrt(np.mean(side[:max_n] ** 2)) + 1e-12) / (np.sqrt(np.mean(mid[:max_n] ** 2)) + 1e-12)))
    return {
        "estimated_bpm": round(bpm_est, 2),
        "key_center_pc": _NOTE_NAMES[top_idx],
        "hp_ratio_db": round(hp_ratio_db, 2),
        "spectral_centroid_hz": round(cent, 1),
        "rolloff_85_hz": round(rolloff, 1),
        "sm_db": round(sm_db, 2),
    }


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)


def _mel_filterbank(n_fft: int, n_mels: int = 96, f_min: float = 20.0, f_max: float | None = None) -> np.ndarray:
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
    den = (f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2)
    a = num / np.maximum(den, 1e-18)
    f1k = 1000.0**2
    ref = ((12194.0**2) * (f1k**2)) / (
        (f1k + 20.6**2) * np.sqrt((f1k + 107.7**2) * (f1k + 737.9**2)) * (f1k + 12194.0**2)
    )
    return a / ref


_FB_CACHE: dict[tuple[int, int, bool], np.ndarray] = {}


def _get_mel_fb(n_fft: int, n_mels: int, a_weight: bool) -> np.ndarray:
    key = (n_fft, n_mels, a_weight)
    if key not in _FB_CACHE:
        fb = _mel_filterbank(n_fft, n_mels=n_mels)
        if a_weight:
            freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
            fb = fb * _a_weight_curve(freqs)[np.newaxis, :]
        _FB_CACHE[key] = fb
    return _FB_CACHE[key]


def _stft_mel_mag(mono: np.ndarray, n_fft: int, n_mels: int, a_weight: bool) -> np.ndarray:
    hop = max(1, n_fft // 4)
    _, _, zxx = signal.stft(mono.astype(np.float64, copy=False), fs=SAMPLE_RATE, nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(zxx)
    return _get_mel_fb(n_fft, n_mels, a_weight) @ mag


def _single_channel_mrstft_cached(
    pred: np.ndarray,
    tgt_specs: Mapping[int, tuple[np.ndarray, np.ndarray, float]],
    *,
    fft_sizes: Sequence[int],
    n_mels: int,
    a_weight: bool,
    eps: float = 1e-6,
) -> float:
    total = 0.0
    for n_fft in fft_sizes:
        yp = _stft_mel_mag(pred, n_fft, n_mels, a_weight)
        yt, log_yt, norm_yt = tgt_specs[n_fft]
        min_t = min(yp.shape[1], yt.shape[1])
        yp = yp[:, :min_t]
        yt_s = yt[:, :min_t]
        log_l1 = float(np.mean(np.abs(log_yt[:, :min_t] - np.log(yp + eps))))
        sc = float(np.linalg.norm(yt_s - yp) / norm_yt)
        total += log_l1 + sc
    return total / max(1, len(fft_sizes))


def _precompute_target_specs(
    target: np.ndarray,
    fft_sizes: Sequence[int],
    n_mels: int,
    a_weight: bool,
    eps: float = 1e-6,
) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray, float]]]:
    channels = {
        "l": target[0],
        "r": target[1],
        "m": 0.5 * (target[0] + target[1]),
        "s": 0.5 * (target[0] - target[1]),
    }
    cache: dict[str, dict[int, tuple[np.ndarray, np.ndarray, float]]] = {}
    for ch_name, sig in channels.items():
        d: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
        for n_fft in fft_sizes:
            yt = _stft_mel_mag(sig, n_fft, n_mels, a_weight)
            d[n_fft] = (yt, np.log(yt + eps), float(np.linalg.norm(yt) + eps))
        cache[ch_name] = d
    return cache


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
    l_l = _single_channel_mrstft_cached(pred[0], tgt_cache["l"], fft_sizes=fft_sizes, n_mels=n_mels, a_weight=a_weight)
    l_r = _single_channel_mrstft_cached(pred[1], tgt_cache["r"], fft_sizes=fft_sizes, n_mels=n_mels, a_weight=a_weight)
    l_lr = 0.5 * (l_l + l_r)
    l_m = _single_channel_mrstft_cached(0.5 * (pred[0] + pred[1]), tgt_cache["m"], fft_sizes=fft_sizes, n_mels=n_mels, a_weight=a_weight)
    l_s = _single_channel_mrstft_cached(0.5 * (pred[0] - pred[1]), tgt_cache["s"], fft_sizes=fft_sizes, n_mels=n_mels, a_weight=a_weight)
    total = alpha_lr * l_lr + alpha_m * l_m + alpha_s * l_s
    return {"total": float(total), "l_lr": float(l_lr), "l_m": float(l_m), "l_s": float(l_s)}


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
    p = pred.data if isinstance(pred, AudioBuffer) else np.asarray(pred, dtype=np.float32)
    t = target.data if isinstance(target, AudioBuffer) else np.asarray(target, dtype=np.float32)
    if p.ndim == 1:
        p = np.vstack([p, p])
    if t.ndim == 1:
        t = np.vstack([t, t])
    n = min(p.shape[1], t.shape[1])
    if n < 64:
        return {"total": 0.0, "l_lr": 0.0, "l_m": 0.0, "l_s": 0.0}
    p = p[:, :n].astype(np.float64, copy=False)
    t = t[:, :n].astype(np.float64, copy=False)
    cache = _precompute_target_specs(t, fft_sizes, n_mels, a_weight)
    return _mrstft_from_cache(
        p, cache, fft_sizes=fft_sizes, n_mels=n_mels, a_weight=a_weight, alpha_lr=alpha_lr, alpha_m=alpha_m, alpha_s=alpha_s
    )


def stereo_metrics(buf: AudioBuffer | np.ndarray) -> dict[str, float]:
    """Compute Side/Mid ratio (dB), phase correlation, sub (<120Hz) correlation, and centroid (Hz)."""
    data = (buf.data if isinstance(buf, AudioBuffer) else np.asarray(buf, dtype=np.float32)).astype(np.float64, copy=False)
    if data.ndim == 1:
        data = np.vstack([data, data])
    left, right = data[0], data[1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    mid_rms = float(np.sqrt(np.mean(mid**2)))
    side_rms = float(np.sqrt(np.mean(side**2)))
    sm_db = float(20.0 * np.log10((side_rms + 1e-12) / (mid_rms + 1e-12)))

    denom = float(np.linalg.norm(left) * np.linalg.norm(right)) + 1e-18
    corr = float(np.dot(left, right) / denom)

    sos_sub = signal.butter(4, 120.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    sl = signal.sosfilt(sos_sub, left)
    sr_ = signal.sosfilt(sos_sub, right)
    sub_corr = float(np.dot(sl, sr_) / (float(np.linalg.norm(sl) * np.linalg.norm(sr_)) + 1e-18))

    mag = np.abs(np.fft.rfft(mid * np.hanning(mid.size)))
    freqs = np.fft.rfftfreq(mid.size, 1.0 / SAMPLE_RATE)
    centroid_hz = float(np.sum(freqs * mag) / (np.sum(mag) + 1e-18))
    return {"sm_db": sm_db, "phase_corr": corr, "sub_corr": sub_corr, "centroid_hz": centroid_hz}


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


def _apply_zero_phase_eq(data: np.ndarray, band_gains_db: Sequence[float], edges_hz: Sequence[float]) -> np.ndarray:
    """Apply smooth zero-phase FIR EQ inspired by paper Eq. (7)."""
    n = data.shape[1]
    n_fft = 1 << int(np.ceil(np.log2(max(2048, n))))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
    log_f = np.log2(np.maximum(freqs, 10.0))
    centers = [float(np.sqrt(edges_hz[i] * edges_hz[i + 1])) for i in range(len(edges_hz) - 1)]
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
        proc = _apply_zero_phase_eq(data, node.params["gains_db"], node.params["edges_hz"])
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
                proc[ch, 2 * d :] += data[1 - ch, :-2 * d] * (decay * 0.55)
    else:
        return data
    w = float(np.clip(node.wet, 0.0, 1.0))
    return (1.0 - w) * data + w * proc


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
    for node in nodes:
        if node.track == "master":
            if node.proc_type == "stereo_imager" and master_width_sub_safe and node.active:
                crossover_hz = float(node.params.get("crossover_hz", 180.0))
                sos_lp = signal.butter(4, crossover_hz, btype="lowpass", fs=SAMPLE_RATE, output="sos")
                low = signal.sosfiltfilt(sos_lp, mix, axis=1)
                high = mix - low
                high = _apply_node(high, node)
                mix = low + high
            else:
                mix = _apply_node(mix, node)
    return mix


def reverse_engineer_mix(
    stems: Mapping[str, AudioBuffer],
    target: AudioBuffer,
    *,
    tolerance: float = 0.01,
    eq_edges_hz: Sequence[float] = (25, 40, 63, 100, 160, 250, 400, 630, 1000, 1600, 2500, 4000, 6300, 10000, 16000),
    optimize_eq: bool = True,
    fft_sizes: Sequence[int] = (512, 1024, 2048),
    sm_penalty_weight: float = 0.05,
    max_opt_seconds: float = 2.5,
) -> ReverseEngineerResult:
    """Estimate & iteratively prune a mixing graph matching `stems` to `target` (arXiv:2509.15948)."""
    if not stems:
        raise ValueError("stems must be non-empty.")

    n_samples = min(target.num_samples, *(s.num_samples for s in stems.values()))
    tgt = target.data[:, :n_samples].astype(np.float64, copy=False)
    stem_arrs = {k: v.data[:, :n_samples].astype(np.float64, copy=False) for k, v in stems.items()}
    names = list(stem_arrs)

    # Precompute target STFT spectra once for fast evaluation.
    full_tgt_cache = _precompute_target_specs(tgt, fft_sizes, 96, True)
    base_mix = np.sum(np.stack(list(stem_arrs.values()), axis=0), axis=0)
    base_loss = _mrstft_from_cache(base_mix, full_tgt_cache, fft_sizes=fft_sizes, n_mels=96, a_weight=True)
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
        nodes.append(ProcessorNode(track=name, proc_type="gain", params={"gain_db": 0.0}, wet=1.0))
        nodes.append(ProcessorNode(track=name, proc_type="stereo_imager", params={"width": 1.0}, wet=0.0))
        nodes.append(ProcessorNode(track=name, proc_type="reverb", params={"delay_ms": 24.0, "decay": 0.35}, wet=0.0))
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
        params={"edges_hz": list(eq_edges_hz), "gains_db": [0.0] * (len(eq_edges_hz) - 1)},
        wet=1.0,
        active=optimize_eq,
    )
    nodes.append(master_eq)

    def _loss_full(mix_arr: np.ndarray) -> float:
        return _mrstft_from_cache(mix_arr, full_tgt_cache, fft_sizes=fft_sizes, n_mels=96, a_weight=True)["total"]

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
    tgt_env = np.sqrt(np.mean(tgt_mid_opt[: n_env * env_step].reshape(n_env, env_step) ** 2, axis=1) + 1e-12)
    tgt_env_z = (tgt_env - float(np.mean(tgt_env))) / (float(np.std(tgt_env)) + 1e-9)

    def _gain_obj(gains_db: np.ndarray) -> float:
        g_lin = np.power(10.0, np.clip(gains_db, -14.0, 3.0) / 20.0)[:, np.newaxis, np.newaxis]
        mix_p = np.sum(raw_opt_stack * g_lin, axis=0)
        mr = _mrstft_from_cache(mix_p, opt_tgt_cache, fft_sizes=opt_fft, n_mels=64, a_weight=True)["total"]
        m_mid = 0.5 * (mix_p[0] + mix_p[1])
        m_env = np.sqrt(np.mean(m_mid[: n_env * env_step].reshape(n_env, env_step) ** 2, axis=1) + 1e-12)
        m_env_z = (m_env - float(np.mean(m_env))) / (float(np.std(m_env)) + 1e-9)
        env_corr = float(np.mean(tgt_env_z * m_env_z))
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

    # Fine-tune master zero-phase EQ directly in band-power dB space (like-for-like units).
    if optimize_eq:
        pre_eq_mix = _eval_graph(stem_arrs, [n for n in nodes if n is not master_eq])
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

    # Quick greedy check on per-stem stereo imager & reverb (using cached proxy STFT for speed).
    cur_best = _loss_full(_eval_graph(stem_arrs, nodes))
    for node in nodes:
        if node.track == "master" or node.proc_type not in ("stereo_imager", "reverb") or (node.track == "sub" and node.proc_type in ("reverb", "stereo_imager")):
            continue
        if node.proc_type == "stereo_imager":
            node.params["width"] = 1.65
            node.wet = 0.5
        else:
            node.wet = 0.22
        cand_loss = _loss_full(_eval_graph(stem_arrs, nodes))
        if cand_loss < cur_best - 1e-3:
            cur_best = cand_loss
        else:
            node.wet = 0.0

    # Match master stereo width (>180 Hz) carefully via bounded grid search using combined loss + S/M target.
    cur_mix = _eval_graph(stem_arrs, nodes)
    cur_sm = stereo_metrics(cur_mix)["sm_db"]
    if target_sm > -45.0 and cur_sm > -55.0:
        w_est = float(np.clip(10.0 ** ((target_sm - cur_sm) / 20.0), 0.4, 2.6))
        master_imager.params["width"] = round(w_est, 3)
        cand_w_loss = _prune_loss_fn(_eval_graph(stem_arrs, nodes))
        if cand_w_loss > _prune_loss_fn(cur_mix) + 0.05:
            # Blend halfway if full analytic width hurts MRSTFT too much
            master_imager.params["width"] = round(0.5 * (1.0 + w_est), 3)

    full_mix = _eval_graph(stem_arrs, nodes)
    full_loss = _mrstft_from_cache(full_mix, full_tgt_cache, fft_sizes=fft_sizes, n_mels=96, a_weight=True)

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
        cand_loss = _prune_loss_fn(_eval_graph(stem_arrs, nodes))
        if cand_loss <= l_min + tolerance:
            l_min = min(l_min, cand_loss)
        else:
            node.active = True

    pruned_mix = _eval_graph(stem_arrs, nodes)
    pruned_loss = _mrstft_from_cache(pruned_mix, full_tgt_cache, fft_sizes=fft_sizes, n_mels=96, a_weight=True)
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
