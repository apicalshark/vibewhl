"""Stateful stereo-linked dynamics processors (Compressor and NoiseGate)."""

from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

_JIT_LOCK = threading.Lock()
_JIT_KERNEL_CACHE: dict[str, Any] = {}


def _get_jit_kernel(fn: Any) -> Any:
    """Lazily compile a module-level dynamics kernel once with Numba, or fall back to Python."""
    key = fn.__qualname__
    cached = _JIT_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    with _JIT_LOCK:
        cached = _JIT_KERNEL_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            from numba import njit
        except ImportError:  # pragma: no cover - optional JIT fallback
            _JIT_KERNEL_CACHE[key] = fn
            return fn
        compiled = njit(cache=True)(fn)
        _JIT_KERNEL_CACHE[key] = compiled
        return compiled


def _compressor_kernel(
    left: np.ndarray,
    right: np.ndarray,
    out_l: np.ndarray,
    out_r: np.ndarray,
    threshold_db: float,
    inv_ratio_slope: float,
    att_coeff: float,
    rel_coeff: float,
    stereo_link: float,
    env_l: float,
    env_r: float,
) -> tuple[float, float]:
    n = left.shape[0]
    one_minus_att = 1.0 - att_coeff
    one_minus_rel = 1.0 - rel_coeff
    unlinked = 1.0 - stereo_link
    inv_ln10_20 = 20.0 / math.log(10.0)
    ln10_20 = math.log(10.0) / 20.0

    for i in range(n):
        xl = float(left[i])
        xr = float(right[i])
        al = abs(xl)
        ar = abs(xr)
        linked = max(al, ar)
        dl = stereo_link * linked + unlinked * al
        dr = stereo_link * linked + unlinked * ar

        if dl > env_l:
            env_l = att_coeff * env_l + one_minus_att * dl
        else:
            env_l = rel_coeff * env_l + one_minus_rel * dl
        if env_l < 1e-30:
            env_l = 0.0

        if stereo_link >= 1.0:
            env_r = env_l
        else:
            if dr > env_r:
                env_r = att_coeff * env_r + one_minus_att * dr
            else:
                env_r = rel_coeff * env_r + one_minus_rel * dr
            if env_r < 1e-30:
                env_r = 0.0

        gl = 1.0
        if env_l > 1e-12:
            env_l_db = math.log(env_l) * inv_ln10_20
            if env_l_db > threshold_db:
                gr_db = (threshold_db - env_l_db) * inv_ratio_slope
                gl = math.exp(gr_db * ln10_20)

        if stereo_link >= 1.0:
            gr = gl
        else:
            gr = 1.0
            if env_r > 1e-12:
                env_r_db = math.log(env_r) * inv_ln10_20
                if env_r_db > threshold_db:
                    gr_db = (threshold_db - env_r_db) * inv_ratio_slope
                    gr = math.exp(gr_db * ln10_20)

        out_l[i] = xl * gl
        out_r[i] = xr * gr

    return env_l, env_r


def _noise_gate_kernel(
    left: np.ndarray,
    right: np.ndarray,
    out_l: np.ndarray,
    out_r: np.ndarray,
    threshold_db: float,
    ratio_minus_one: float,
    att_coeff: float,
    rel_coeff: float,
    det_rel_coeff: float,
    stereo_link: float,
    env_l: float,
    env_r: float,
    gain_l: float,
    gain_r: float,
) -> tuple[float, float, float, float]:
    n = left.shape[0]
    one_minus_att = 1.0 - att_coeff
    one_minus_rel = 1.0 - rel_coeff
    one_minus_det_rel = 1.0 - det_rel_coeff
    unlinked = 1.0 - stereo_link
    inv_ln10_20 = 20.0 / math.log(10.0)
    ln10_20 = math.log(10.0) / 20.0

    for i in range(n):
        xl = float(left[i])
        xr = float(right[i])
        al = abs(xl)
        ar = abs(xr)
        linked = max(al, ar)
        dl = stereo_link * linked + unlinked * al
        dr = stereo_link * linked + unlinked * ar

        # Fast-attack peak detector so gate opens promptly on transients
        if dl > env_l:
            env_l = dl
        else:
            env_l = det_rel_coeff * env_l + one_minus_det_rel * dl
        if env_l < 1e-30:
            env_l = 0.0

        if stereo_link >= 1.0:
            env_r = env_l
        else:
            if dr > env_r:
                env_r = dr
            else:
                env_r = det_rel_coeff * env_r + one_minus_det_rel * dr
            if env_r < 1e-30:
                env_r = 0.0

        # Target gate gain for Left
        if env_l <= 1e-12:
            target_l = 0.0
        else:
            env_l_db = math.log(env_l) * inv_ln10_20
            if env_l_db >= threshold_db:
                target_l = 1.0
            else:
                gr_db = (env_l_db - threshold_db) * ratio_minus_one
                gr_db = max(gr_db, -120.0)
                target_l = math.exp(gr_db * ln10_20)

        if target_l > gain_l:
            gain_l = att_coeff * gain_l + one_minus_att * target_l
        else:
            gain_l = rel_coeff * gain_l + one_minus_rel * target_l
        if gain_l < 1e-30:
            gain_l = 0.0

        if stereo_link >= 1.0:
            gain_r = gain_l
        else:
            if env_r <= 1e-12:
                target_r = 0.0
            else:
                env_r_db = math.log(env_r) * inv_ln10_20
                if env_r_db >= threshold_db:
                    target_r = 1.0
                else:
                    gr_db = (env_r_db - threshold_db) * ratio_minus_one
                    gr_db = max(gr_db, -120.0)
                    target_r = math.exp(gr_db * ln10_20)
            if target_r > gain_r:
                gain_r = att_coeff * gain_r + one_minus_att * target_r
            else:
                gain_r = rel_coeff * gain_r + one_minus_rel * target_r
            if gain_r < 1e-30:
                gain_r = 0.0

        out_l[i] = xl * gain_l
        out_r[i] = xr * gain_r

    return env_l, env_r, gain_l, gain_r


COMPRESSOR_MODELS: frozenset[str] = frozenset(
    {"clean", "vca_glue", "fet", "vari_mu", "opto"}
)
COMPRESSOR_DETECTORS: frozenset[str] = frozenset({"peak", "rms"})


def _apply_sc_filter(
    x: np.ndarray, *, hpf_hz: float = 0.0, lpf_hz: float = 0.0
) -> np.ndarray:
    """Apply optional 2nd-order Butterworth HPF/LPF to a (2, N) float64 sidechain signal."""
    if hpf_hz <= 0.0 and lpf_hz <= 0.0:
        return x
    from scipy import signal

    from vibewhl.core.dsp import safe_sosfilt

    nyq = 0.5 * float(SAMPLE_RATE)
    sc = x
    if hpf_hz > 0.0:
        wn = min(0.99, max(1e-4, float(hpf_hz) / nyq))
        sos = signal.butter(2, wn, btype="highpass", output="sos")
        sc = safe_sosfilt(sos, sc, axis=1)
    if lpf_hz > 0.0:
        wn = min(0.99, max(1e-4, float(lpf_hz) / nyq))
        sos = signal.butter(2, wn, btype="lowpass", output="sos")
        sc = safe_sosfilt(sos, sc, axis=1)
    return np.ascontiguousarray(sc, dtype=np.float64)


class StereoCompressor:
    """Stateful stereo-linked dynamic range compressor with character models and chunk streaming support."""

    def __init__(
        self,
        *,
        threshold_db: float = -18.0,
        ratio: float = 3.5,
        attack_ms: float = 8.0,
        release_ms: float = 90.0,
        stereo_link: float = 1.0,
        model: str = "clean",
        knee_db: float = 0.0,
        detector: str = "peak",
        sc_hpf_hz: float = 0.0,
        auto_release: bool = False,
        auto_gain: bool = False,
        mid_side: bool = False,
        makeup_db: float = 0.0,
        mix: float = 1.0,
        sidechain: AudioBuffer | None = None,
    ) -> None:
        model_key = str(model).strip().lower()
        if model_key not in COMPRESSOR_MODELS:
            raise ValueError(
                f"compressor model must be one of {sorted(COMPRESSOR_MODELS)}, got {model!r}"
            )
        det_key = str(detector).strip().lower()
        if det_key not in COMPRESSOR_DETECTORS:
            raise ValueError(
                f"compressor detector must be one of {sorted(COMPRESSOR_DETECTORS)}, got {detector!r}"
            )
        self.threshold_db = float(threshold_db)
        self.ratio = float(ratio)
        self.attack_ms = float(attack_ms)
        self.release_ms = float(release_ms)
        self.stereo_link = float(np.clip(float(stereo_link), 0.0, 1.0))
        self.model = model_key
        self.knee_db = max(0.0, float(knee_db))
        self.detector = det_key
        self.sc_hpf_hz = max(0.0, float(sc_hpf_hz))
        self.auto_release = bool(auto_release)
        self.auto_gain = bool(auto_gain)
        self.mid_side = bool(mid_side)
        self.makeup_db = float(makeup_db)
        self.mix = float(np.clip(float(mix), 0.0, 1.0))
        self.sidechain: AudioBuffer | None = sidechain
        self._env_l: float = 0.0
        self._env_r: float = 0.0
        self._slow_l: float = 0.0
        self._slow_r: float = 0.0

    def reset(self) -> None:
        """Clear persistent envelope state."""
        self._env_l = 0.0
        self._env_r = 0.0
        self._slow_l = 0.0
        self._slow_r = 0.0

    def _is_fast_clean_path(self) -> bool:
        return (
            self.model == "clean"
            and self.knee_db == 0.0
            and self.detector == "peak"
            and self.sc_hpf_hz == 0.0
            and not self.auto_release
            and not self.auto_gain
            and not self.mid_side
            and self.makeup_db == 0.0
            and self.mix >= 1.0
            and self.sidechain is None
        )

    def _compute_auto_makeup_db(self) -> float:
        slope = max(0.0, 1.0 - 1.0 / max(1.0, self.ratio))
        return float(np.clip(-self.threshold_db * slope * 0.45, 0.0, 18.0))

    def process(self, buf: AudioBuffer, *, reset: bool = True) -> AudioBuffer:
        if buf.num_samples == 0:
            if reset:
                self.reset()
            return AudioBuffer.silence(0)
        if reset:
            self.reset()
        if self.mix <= 0.0:
            return AudioBuffer(buf.data.copy())

        x = np.ascontiguousarray(buf.data, dtype=np.float64)
        if self._is_fast_clean_path():
            out_l = np.empty(buf.num_samples, dtype=np.float64)
            out_r = np.empty(buf.num_samples, dtype=np.float64)
            att_s = max(1e-6, self.attack_ms * 1e-3)
            rel_s = max(1e-6, self.release_ms * 1e-3)
            att_coeff = math.exp(-1.0 / (att_s * SAMPLE_RATE))
            rel_coeff = math.exp(-1.0 / (rel_s * SAMPLE_RATE))
            inv_ratio_slope = 1.0 - (1.0 / max(1.0, self.ratio))
            kernel = _get_jit_kernel(_compressor_kernel)
            self._env_l, self._env_r = kernel(
                x[0],
                x[1],
                out_l,
                out_r,
                self.threshold_db,
                inv_ratio_slope,
                att_coeff,
                rel_coeff,
                self.stereo_link,
                self._env_l,
                self._env_r,
            )
            return AudioBuffer(np.vstack([out_l, out_r]).astype(np.float32))

        dry = x
        if self.mid_side:
            inv_s2 = 1.0 / math.sqrt(2.0)
            proc_in = np.vstack([(x[0] + x[1]) * inv_s2, (x[0] - x[1]) * inv_s2])
        else:
            proc_in = x

        if self.sidechain is not None:
            sc_raw = self.sidechain.pad_or_trim(buf.num_samples).data.astype(np.float64)
            if self.mid_side:
                inv_s2 = 1.0 / math.sqrt(2.0)
                sc_in = np.vstack(
                    [(sc_raw[0] + sc_raw[1]) * inv_s2, (sc_raw[0] - sc_raw[1]) * inv_s2]
                )
            else:
                sc_in = sc_raw
            sc = _apply_sc_filter(sc_in, hpf_hz=self.sc_hpf_hz)
        else:
            sc = _apply_sc_filter(proc_in, hpf_hz=self.sc_hpf_hz)

        # Character-model defaults for knee, ballistics, and harmonic color
        eff_knee = self.knee_db
        eff_att = self.attack_ms
        eff_rel = self.release_ms
        eff_ratio = self.ratio
        use_auto_rel = self.auto_release
        use_rms = self.detector == "rms"
        harm_drive = 0.0
        harm_asym = 0.0
        if self.model == "vca_glue":
            eff_knee = max(eff_knee, 3.0)
            use_auto_rel = True
            harm_drive = 0.08
        elif self.model == "fet":
            eff_att = min(eff_att, max(0.05, eff_att * 0.4))
            eff_knee = max(eff_knee, 1.5)
            harm_drive = 0.22
            harm_asym = 0.06
        elif self.model == "vari_mu":
            eff_knee = max(eff_knee, 8.0)
            use_rms = True
            harm_drive = 0.16
            harm_asym = 0.09
        elif self.model == "opto":
            eff_att = max(eff_att, 10.0)
            eff_knee = max(eff_knee, 4.5)
            use_auto_rel = True
            use_rms = True
            harm_drive = 0.10
            harm_asym = 0.04

        n = buf.num_samples
        hop = 32
        n_blocks = (n + hop - 1) // hop
        pad = n_blocks * hop - n
        sc_pad = np.pad(sc, ((0, 0), (0, pad))) if pad else sc
        sc_blk = sc_pad.reshape(2, n_blocks, hop)
        if use_rms:
            det_blk = np.sqrt(np.mean(sc_blk * sc_blk, axis=2))
        else:
            det_blk = np.max(np.abs(sc_blk), axis=2)

        dt = hop / float(SAMPLE_RATE)
        att_c = math.exp(-dt / max(1e-6, eff_att * 1e-3))
        rel_c = math.exp(-dt / max(1e-6, eff_rel * 1e-3))
        slow_rel_c = math.exp(-dt / max(1e-6, max(eff_rel * 4.5, 450.0) * 1e-3))
        slope = 1.0 - (1.0 / max(1.0, eff_ratio))
        link = self.stereo_link
        unlink = 1.0 - link
        half_k = 0.5 * eff_knee

        env_l, env_r = self._env_l, self._env_r
        slow_l, slow_r = self._slow_l, self._slow_r
        gr_db = np.zeros((2, n_blocks), dtype=np.float64)

        for i in range(n_blocks):
            al = float(det_blk[0, i])
            ar = float(det_blk[1, i])
            linked = max(al, ar)
            dl = link * linked + unlink * al
            dr = link * linked + unlink * ar

            env_l = (
                att_c * env_l + (1.0 - att_c) * dl
                if dl > env_l
                else rel_c * env_l + (1.0 - rel_c) * dl
            )
            if use_auto_rel:
                slow_l = (
                    att_c * slow_l + (1.0 - att_c) * dl
                    if dl > slow_l
                    else slow_rel_c * slow_l + (1.0 - slow_rel_c) * dl
                )
                eff_env_l = 0.65 * env_l + 0.35 * slow_l
            else:
                eff_env_l = env_l

            if link >= 1.0:
                env_r = env_l
                slow_r = slow_l
                eff_env_r = eff_env_l
            else:
                env_r = (
                    att_c * env_r + (1.0 - att_c) * dr
                    if dr > env_r
                    else rel_c * env_r + (1.0 - rel_c) * dr
                )
                if use_auto_rel:
                    slow_r = (
                        att_c * slow_r + (1.0 - att_c) * dr
                        if dr > slow_r
                        else slow_rel_c * slow_r + (1.0 - slow_rel_c) * dr
                    )
                    eff_env_r = 0.65 * env_r + 0.35 * slow_r
                else:
                    eff_env_r = env_r

            for ch_idx, e_val in ((0, eff_env_l), (1, eff_env_r)):
                if e_val > 1e-12:
                    lvl_db = 20.0 * math.log10(e_val)
                    over = lvl_db - self.threshold_db
                    if eff_knee > 1e-9:
                        if over <= -half_k:
                            g_db = 0.0
                        elif over < half_k:
                            g_db = -slope * ((over + half_k) ** 2) / (2.0 * eff_knee)
                        else:
                            g_db = -slope * over
                    else:
                        g_db = -slope * over if over > 0.0 else 0.0
                    # Vari-mu progressive ratio increase at deeper gain reduction
                    if self.model == "vari_mu" and over > 0.0:
                        g_db *= 1.0 + min(0.35, over / 36.0)
                    gr_db[ch_idx, i] = g_db

        self._env_l, self._env_r = env_l, env_r
        self._slow_l, self._slow_r = slow_l, slow_r

        centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * hop
        idx_arr = np.arange(n, dtype=np.float64)
        total_makeup = self.makeup_db + (
            self._compute_auto_makeup_db() if self.auto_gain else 0.0
        )
        gain_l = np.power(
            10.0, (np.interp(idx_arr, centers, gr_db[0]) + total_makeup) / 20.0
        )
        gain_r = np.power(
            10.0, (np.interp(idx_arr, centers, gr_db[1]) + total_makeup) / 20.0
        )

        wet = np.empty_like(proc_in)
        wet[0] = proc_in[0] * gain_l
        wet[1] = proc_in[1] * gain_r

        if harm_drive > 0.0:
            wet = (1.0 - harm_drive) * wet + harm_drive * np.tanh(
                wet * (1.0 + harm_drive) + harm_asym * wet * wet
            )

        if self.mid_side:
            inv_s2 = 1.0 / math.sqrt(2.0)
            wet = np.vstack([(wet[0] + wet[1]) * inv_s2, (wet[0] - wet[1]) * inv_s2])

        if self.mix < 1.0:
            wet = (1.0 - self.mix) * dry + self.mix * wet
        return AudioBuffer(wet.astype(np.float32))

    def __call__(self, buf: AudioBuffer, *, reset: bool = True) -> AudioBuffer:
        return self.process(buf, reset=reset)


class StereoNoiseGate:
    """Stateful stereo-linked noise gate / downward expander with chunk streaming support."""

    def __init__(
        self,
        *,
        threshold_db: float = -40.0,
        ratio: float = 10.0,
        attack_ms: float = 1.0,
        release_ms: float = 100.0,
        stereo_link: float = 1.0,
        range_db: float = -120.0,
        hold_ms: float = 0.0,
        hysteresis_db: float = 0.0,
        sc_hpf_hz: float = 0.0,
        sc_lpf_hz: float = 0.0,
        sidechain: AudioBuffer | None = None,
    ) -> None:
        self.threshold_db = float(threshold_db)
        self.ratio = float(ratio)
        self.attack_ms = float(attack_ms)
        self.release_ms = float(release_ms)
        self.stereo_link = float(np.clip(float(stereo_link), 0.0, 1.0))
        self.range_db = float(np.clip(float(range_db), -120.0, 0.0))
        self.hold_ms = max(0.0, float(hold_ms))
        self.hysteresis_db = max(0.0, float(hysteresis_db))
        self.sc_hpf_hz = max(0.0, float(sc_hpf_hz))
        self.sc_lpf_hz = max(0.0, float(sc_lpf_hz))
        self.sidechain: AudioBuffer | None = sidechain
        self._env_l: float = 0.0
        self._env_r: float = 0.0
        self._gain_l: float = 0.0
        self._gain_r: float = 0.0
        self._hold_l: int = 0
        self._hold_r: int = 0
        self._open_l: bool = False
        self._open_r: bool = False

    def reset(self) -> None:
        """Clear persistent envelope and gain state."""
        self._env_l = 0.0
        self._env_r = 0.0
        self._gain_l = 0.0
        self._gain_r = 0.0
        self._hold_l = 0
        self._hold_r = 0
        self._open_l = False
        self._open_r = False

    def _is_fast_legacy_path(self) -> bool:
        return (
            self.range_db <= -119.9
            and self.hold_ms == 0.0
            and self.hysteresis_db == 0.0
            and self.sc_hpf_hz == 0.0
            and self.sc_lpf_hz == 0.0
            and self.sidechain is None
        )

    def process(self, buf: AudioBuffer, *, reset: bool = True) -> AudioBuffer:
        if buf.num_samples == 0:
            if reset:
                self.reset()
            return AudioBuffer.silence(0)
        if reset:
            self.reset()
        x = np.ascontiguousarray(buf.data, dtype=np.float64)
        if self._is_fast_legacy_path():
            out_l = np.empty(buf.num_samples, dtype=np.float64)
            out_r = np.empty(buf.num_samples, dtype=np.float64)
            att_s = max(1e-6, self.attack_ms * 1e-3)
            rel_s = max(1e-6, self.release_ms * 1e-3)
            att_coeff = math.exp(-1.0 / (att_s * SAMPLE_RATE))
            rel_coeff = math.exp(-1.0 / (rel_s * SAMPLE_RATE))
            det_rel_coeff = math.exp(-1.0 / (0.015 * SAMPLE_RATE))
            ratio_minus_one = max(0.0, self.ratio - 1.0)
            kernel = _get_jit_kernel(_noise_gate_kernel)
            self._env_l, self._env_r, self._gain_l, self._gain_r = kernel(
                x[0],
                x[1],
                out_l,
                out_r,
                self.threshold_db,
                ratio_minus_one,
                att_coeff,
                rel_coeff,
                det_rel_coeff,
                self.stereo_link,
                self._env_l,
                self._env_r,
                self._gain_l,
                self._gain_r,
            )
            return AudioBuffer(np.vstack([out_l, out_r]).astype(np.float32))

        det_src = (
            self.sidechain.pad_or_trim(buf.num_samples).data.astype(np.float64)
            if self.sidechain is not None
            else x
        )
        sc = _apply_sc_filter(det_src, hpf_hz=self.sc_hpf_hz, lpf_hz=self.sc_lpf_hz)
        n = buf.num_samples
        hop = 16
        n_blocks = (n + hop - 1) // hop
        pad = n_blocks * hop - n
        sc_pad = np.pad(sc, ((0, 0), (0, pad))) if pad else sc
        det_blk = np.max(np.abs(sc_pad.reshape(2, n_blocks, hop)), axis=2)

        dt = hop / float(SAMPLE_RATE)
        att_c = math.exp(-dt / max(1e-6, self.attack_ms * 1e-3))
        rel_c = math.exp(-dt / max(1e-6, self.release_ms * 1e-3))
        det_rel_c = math.exp(-dt / 0.015)
        hold_blocks = round((self.hold_ms * 1e-3) / dt)
        open_thresh = self.threshold_db
        close_thresh = self.threshold_db - self.hysteresis_db
        ratio_m1 = max(0.0, self.ratio - 1.0)
        floor_lin = 10.0 ** (self.range_db / 20.0)
        link = self.stereo_link
        unlink = 1.0 - link

        env = [self._env_l, self._env_r]
        gain = [max(self._gain_l, floor_lin), max(self._gain_r, floor_lin)]
        hold_rem = [self._hold_l, self._hold_r]
        is_open = [self._open_l, self._open_r]
        gains_blk = np.empty((2, n_blocks), dtype=np.float64)

        for i in range(n_blocks):
            al = float(det_blk[0, i])
            ar = float(det_blk[1, i])
            linked = max(al, ar)
            d_vals = (link * linked + unlink * al, link * linked + unlink * ar)
            for ch in range(2):
                if ch == 1 and link >= 1.0:
                    env[1], gain[1], hold_rem[1], is_open[1] = (
                        env[0],
                        gain[0],
                        hold_rem[0],
                        is_open[0],
                    )
                    gains_blk[1, i] = gain[1]
                    continue
                d = d_vals[ch]
                env[ch] = (
                    d if d > env[ch] else det_rel_c * env[ch] + (1.0 - det_rel_c) * d
                )
                lvl_db = 20.0 * math.log10(max(env[ch], 1e-12))
                if lvl_db >= open_thresh:
                    is_open[ch] = True
                    hold_rem[ch] = hold_blocks
                    target = 1.0
                elif is_open[ch] and lvl_db >= close_thresh:
                    hold_rem[ch] = hold_blocks
                    target = 1.0
                elif hold_rem[ch] > 0:
                    hold_rem[ch] -= 1
                    target = 1.0
                else:
                    is_open[ch] = False
                    gr_db = max(self.range_db, (lvl_db - close_thresh) * ratio_m1)
                    target = max(floor_lin, 10.0 ** (gr_db / 20.0))
                if target > gain[ch]:
                    gain[ch] = att_c * gain[ch] + (1.0 - att_c) * target
                else:
                    gain[ch] = rel_c * gain[ch] + (1.0 - rel_c) * target
                gains_blk[ch, i] = max(floor_lin, gain[ch])

        self._env_l, self._env_r = env[0], env[1]
        self._gain_l, self._gain_r = gain[0], gain[1]
        self._hold_l, self._hold_r = hold_rem[0], hold_rem[1]
        self._open_l, self._open_r = is_open[0], is_open[1]

        centers = (np.arange(n_blocks, dtype=np.float64) + 0.5) * hop
        idx_arr = np.arange(n, dtype=np.float64)
        out = np.empty_like(x)
        out[0] = x[0] * np.interp(idx_arr, centers, gains_blk[0])
        out[1] = x[1] * np.interp(idx_arr, centers, gains_blk[1])
        return AudioBuffer(out.astype(np.float32))

    def __call__(self, buf: AudioBuffer, *, reset: bool = True) -> AudioBuffer:
        return self.process(buf, reset=reset)
