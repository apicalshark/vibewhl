"""Stateful stereo-linked dynamics processors (Compressor and NoiseGate)."""

from __future__ import annotations

import math

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer

try:
    from numba import njit as _njit
except ImportError:  # pragma: no cover - optional JIT fallback

    def _njit(*_args: object, **_kwargs: object):  # type: ignore[no-untyped-def,no-redef]
        def _wrap(fn):  # type: ignore[no-untyped-def]
            return fn

        return _wrap


@_njit(cache=True)  # type: ignore[misc]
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


@_njit(cache=True)  # type: ignore[misc]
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


class StereoCompressor:
    """Stateful stereo-linked dynamic range compressor with chunk streaming support."""

    def __init__(
        self,
        *,
        threshold_db: float = -18.0,
        ratio: float = 3.5,
        attack_ms: float = 8.0,
        release_ms: float = 90.0,
        stereo_link: float = 1.0,
    ) -> None:
        self.threshold_db = float(threshold_db)
        self.ratio = float(ratio)
        self.attack_ms = float(attack_ms)
        self.release_ms = float(release_ms)
        self.stereo_link = float(np.clip(float(stereo_link), 0.0, 1.0))
        self._env_l: float = 0.0
        self._env_r: float = 0.0

    def reset(self) -> None:
        """Clear persistent envelope state."""
        self._env_l = 0.0
        self._env_r = 0.0

    def process(self, buf: AudioBuffer, *, reset: bool = True) -> AudioBuffer:
        if buf.num_samples == 0:
            if reset:
                self.reset()
            return AudioBuffer.silence(0)
        if reset:
            self.reset()
        x = np.ascontiguousarray(buf.data, dtype=np.float64)
        out_l = np.empty(buf.num_samples, dtype=np.float64)
        out_r = np.empty(buf.num_samples, dtype=np.float64)
        att_s = max(1e-6, self.attack_ms * 1e-3)
        rel_s = max(1e-6, self.release_ms * 1e-3)
        att_coeff = math.exp(-1.0 / (att_s * SAMPLE_RATE))
        rel_coeff = math.exp(-1.0 / (rel_s * SAMPLE_RATE))
        inv_ratio_slope = 1.0 - (1.0 / max(1.0, self.ratio))
        self._env_l, self._env_r = _compressor_kernel(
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
        out = np.vstack([out_l, out_r]).astype(np.float32)
        return AudioBuffer(out)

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
    ) -> None:
        self.threshold_db = float(threshold_db)
        self.ratio = float(ratio)
        self.attack_ms = float(attack_ms)
        self.release_ms = float(release_ms)
        self.stereo_link = float(np.clip(float(stereo_link), 0.0, 1.0))
        self._env_l: float = 0.0
        self._env_r: float = 0.0
        self._gain_l: float = 0.0
        self._gain_r: float = 0.0

    def reset(self) -> None:
        """Clear persistent envelope and gain state."""
        self._env_l = 0.0
        self._env_r = 0.0
        self._gain_l = 0.0
        self._gain_r = 0.0

    def process(self, buf: AudioBuffer, *, reset: bool = True) -> AudioBuffer:
        if buf.num_samples == 0:
            if reset:
                self.reset()
            return AudioBuffer.silence(0)
        if reset:
            self.reset()
        x = np.ascontiguousarray(buf.data, dtype=np.float64)
        out_l = np.empty(buf.num_samples, dtype=np.float64)
        out_r = np.empty(buf.num_samples, dtype=np.float64)
        att_s = max(1e-6, self.attack_ms * 1e-3)
        rel_s = max(1e-6, self.release_ms * 1e-3)
        att_coeff = math.exp(-1.0 / (att_s * SAMPLE_RATE))
        rel_coeff = math.exp(-1.0 / (rel_s * SAMPLE_RATE))
        # Detector peak hold release (~15 ms) prevents false chattering on low-freq cycles
        det_rel_coeff = math.exp(-1.0 / (0.015 * SAMPLE_RATE))
        ratio_minus_one = max(0.0, self.ratio - 1.0)
        self._env_l, self._env_r, self._gain_l, self._gain_r = _noise_gate_kernel(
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
        out = np.vstack([out_l, out_r]).astype(np.float32)
        return AudioBuffer(out)

    def __call__(self, buf: AudioBuffer, *, reset: bool = True) -> AudioBuffer:
        return self.process(buf, reset=reset)
