"""Leaf mastering DSP primitives and master_bus hook storage.

Extracted out of ``vibewhl.fx.master`` so ``vibewhl.fx.chain`` can wrap
``apply_3band_mbc``, ``apply_tape_warmth``, ``apply_ultrasonic_lowpass``,
``apply_soft_clipper``, and ``master_bus`` without forming a cycle with
``vibewhl.fx.master``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import soxr
from scipy import signal

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.fx.oversample import oversampled_process, validate_oversample

_MASTER_BUS_FN: Callable[..., AudioBuffer] | None = None

__all__ = [
    "_apply_3band_mbc",
    "_causal_ar_envelope",
    "_lr4_allpass",
    "_lr4_hp",
    "_lr4_lp",
    "_oversampled_soft_clip",
    "apply_3band_mbc",
    "apply_soft_clipper",
    "apply_tape_warmth",
    "apply_ultrasonic_lowpass",
    "get_master_bus",
    "register_master_bus",
]


def register_master_bus(fn: Callable[..., AudioBuffer]) -> None:
    """Register the ``master_bus`` callable (populated by ``vibewhl.fx``)."""
    global _MASTER_BUS_FN
    _MASTER_BUS_FN = fn


def get_master_bus() -> Callable[..., AudioBuffer]:
    """Return the registered ``master_bus`` callable."""
    if _MASTER_BUS_FN is None:
        raise RuntimeError("master_bus handler is not registered; import vibewhl.fx first.")
    return _MASTER_BUS_FN


def _lr4_lp(x: np.ndarray, fc: float) -> np.ndarray:
    """Causal 4th-order Linkwitz-Riley low-pass (two cascaded 2nd-order Butterworth)."""
    sos = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    return signal.sosfilt(sos, signal.sosfilt(sos, x, axis=1), axis=1)


def _lr4_hp(x: np.ndarray, fc: float) -> np.ndarray:
    """Causal 4th-order Linkwitz-Riley high-pass (two cascaded 2nd-order Butterworth)."""
    sos = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
    return signal.sosfilt(sos, signal.sosfilt(sos, x, axis=1), axis=1)


def _lr4_allpass(x: np.ndarray, fc: float) -> np.ndarray:
    """Causal LR4 all-pass phase compensator matching a split at ``fc``."""
    return _lr4_lp(x, fc) + _lr4_hp(x, fc)


def _causal_ar_envelope(
    linked: np.ndarray, *, attack_ms: float, release_ms: float
) -> np.ndarray:
    """Strictly causal attack/release envelope follower using 1-pole IIR filters."""
    a_att = float(np.exp(-1.0 / max(1.0, (attack_ms / 1000.0) * SAMPLE_RATE)))
    a_rel = float(np.exp(-1.0 / max(1.0, (release_ms / 1000.0) * SAMPLE_RATE)))
    env_att = signal.lfilter([1.0 - a_att], [1.0, -a_att], linked)
    env_rel = signal.lfilter([1.0 - a_rel], [1.0, -a_rel], env_att)
    return np.maximum(env_att, env_rel)


def _apply_3band_mbc(
    data: np.ndarray,
    *,
    ratio_lo: float,
    ratio_mid: float,
    ratio_hi: float,
    thresh_lo: float | None = None,
    thresh_mid: float | None = None,
    thresh_hi: float | None = None,
    low_hz: float = 200.0,
    high_hz: float = 4000.0,
) -> np.ndarray:
    """3-band multiband compression with causal allpass-compensated LR4 crossovers (200/4000 Hz)."""
    if data.shape[1] == 0 or (
        ratio_lo <= 1.01 and ratio_mid <= 1.01 and ratio_hi <= 1.01
    ):
        return data.astype(np.float32, copy=True)

    x = data.astype(np.float64)
    lo_cut = float(np.clip(low_hz, 30.0, 2000.0))
    hi_cut = float(np.clip(high_hz, max(lo_cut + 100.0, 500.0), 18000.0))

    b_lo_raw = _lr4_lp(x, lo_cut)
    rest = _lr4_hp(x, lo_cut)
    b_mid = _lr4_lp(rest, hi_cut)
    b_hi = _lr4_hp(rest, hi_cut)
    b_lo = _lr4_allpass(b_lo_raw, hi_cut)

    def _comp_band(
        band: np.ndarray,
        ratio: float,
        rel_thresh_db: float,
        attack_ms: float,
        release_ms: float,
        abs_thresh: float | None = None,
    ) -> np.ndarray:
        if ratio <= 1.01:
            return band
        band_rms = float(np.sqrt(np.mean(band**2)))
        if band_rms <= 1e-6:
            return band
        if abs_thresh is not None and abs_thresh > 0.0:
            thresh = min(float(abs_thresh), max(band_rms * float(10.0 ** (rel_thresh_db / 20.0)), 1e-4))
        else:
            thresh = max(band_rms * float(10.0 ** (rel_thresh_db / 20.0)), 1e-4)
        linked = np.mean(np.abs(band), axis=0)
        env = _causal_ar_envelope(linked, attack_ms=attack_ms, release_ms=release_ms)
        safe_env = np.maximum(env, 1e-12)
        gain = np.where(
            env > thresh,
            (safe_env / thresh) ** (1.0 / float(ratio) - 1.0),
            1.0,
        )
        return band * gain[np.newaxis, :]

    out = _comp_band(b_lo, ratio_lo, rel_thresh_db=-4.0, attack_ms=15.0, release_ms=120.0, abs_thresh=thresh_lo)
    out += _comp_band(b_mid, ratio_mid, rel_thresh_db=-5.0, attack_ms=10.0, release_ms=90.0, abs_thresh=thresh_mid)
    out += _comp_band(b_hi, ratio_hi, rel_thresh_db=-6.0, attack_ms=5.0, release_ms=60.0, abs_thresh=thresh_hi)
    return out.astype(np.float32)


def apply_3band_mbc(
    buf: AudioBuffer,
    *,
    ratio_lo: float = 2.0,
    ratio_mid: float = 2.2,
    ratio_hi: float = 2.5,
    thresh_lo: float = 0.22,
    thresh_mid: float = 0.18,
    thresh_hi: float = 0.12,
    low_hz: float = 200.0,
    high_hz: float = 4000.0,
) -> AudioBuffer:
    """Apply 3-band causal LR4 multiband compression to an AudioBuffer."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    out = _apply_3band_mbc(
        buf.data,
        ratio_lo=ratio_lo,
        ratio_mid=ratio_mid,
        ratio_hi=ratio_hi,
        thresh_lo=thresh_lo,
        thresh_mid=thresh_mid,
        thresh_hi=thresh_hi,
        low_hz=low_hz,
        high_hz=high_hz,
    )
    return AudioBuffer(out).pad_or_trim(buf.num_samples)


def apply_tape_warmth(
    buf: AudioBuffer, *, warmth: float = 0.0, oversample: int = 4
) -> AudioBuffer:
    """Apply oversampled even-harmonic warm tape saturation with HF roll-off and DC blocker."""
    factor = validate_oversample(oversample)
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if warmth <= 1e-4:
        return AudioBuffer(buf.data.copy())
    w = float(np.clip(warmth, 0.0, 1.0))
    drive = 1.0 + 0.85 * w
    norm = float(np.tanh(drive))

    def _tape_sat(sig: np.ndarray) -> np.ndarray:
        d = sig * drive
        return np.tanh(d + 0.06 * (d**2)) / norm

    dry_tape = buf.data.astype(np.float64)
    sat = oversampled_process(dry_tape, _tape_sat, oversample=factor)
    blended = (1.0 - 0.45 * w) * dry_tape + (0.45 * w) * sat
    sos_lp = signal.butter(
        2, 15500.0 - 2000.0 * w, btype="lowpass", fs=SAMPLE_RATE, output="sos"
    )
    blended = signal.sosfilt(sos_lp, blended, axis=1)
    a_dc = float(np.exp(-2.0 * np.pi * 5.0 / SAMPLE_RATE))
    zi_dc = signal.lfilter_zi([1.0 - a_dc], [1.0, -a_dc])
    lp_dc, _ = signal.lfilter(
        [1.0 - a_dc], [1.0, -a_dc], blended, axis=1, zi=zi_dc[:, np.newaxis] * blended[:, :1]
    )
    blended = blended - lp_dc
    return AudioBuffer(blended.astype(np.float32)).pad_or_trim(buf.num_samples)


def apply_ultrasonic_lowpass(
    buf: AudioBuffer,
    *,
    cutoff_hz: float = 18500.0,
    order: int = 4,
) -> AudioBuffer:
    """Apply a Butterworth ultrasonic lowpass filter to clean dense HF peaks."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    fc = float(np.clip(cutoff_hz, 1000.0, SAMPLE_RATE * 0.49))
    ord_i = max(1, round(float(order)))
    sos = signal.butter(ord_i, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    cleaned = signal.sosfilt(sos, buf.data.astype(np.float64), axis=1).astype(np.float32)
    return AudioBuffer(cleaned).pad_or_trim(buf.num_samples)


def _oversampled_soft_clip(
    data: np.ndarray,
    ceil_db: float,
    *,
    oversample: int = 4,
    quality: str = "VHQ",
) -> np.ndarray:
    """Oversampled tanh soft clipper with reflection edge padding to suppress aliasing."""
    frames_ch = np.ascontiguousarray(data.T, dtype=np.float32)
    n = frames_ch.shape[0]
    if n == 0:
        return data.astype(np.float32, copy=True)
    os_factor = int(max(1, oversample))
    pad = int(min(4096, max(0, n - 1))) if os_factor > 1 and n > 1 else 0
    if pad:
        frames_ch = np.pad(frames_ch, ((pad, pad), (0, 0)), mode="reflect")
    if os_factor > 1:
        os_frames = soxr.resample(
            frames_ch,
            SAMPLE_RATE,
            SAMPLE_RATE * os_factor,
            quality=quality,
        )
    else:
        os_frames = frames_ch.copy()
    ceil_lin = float(10.0 ** ((ceil_db + 0.25) / 20.0))
    os_frames *= np.float32(1.0 / max(1e-6, ceil_lin))
    np.tanh(os_frames, out=os_frames)
    os_frames *= np.float32(ceil_lin)
    if os_factor > 1:
        down = soxr.resample(
            os_frames,
            SAMPLE_RATE * os_factor,
            SAMPLE_RATE,
            quality=quality,
        )
        if pad:
            down = down[pad : pad + n]
    else:
        down = os_frames
    if down.shape[0] < n:
        down = np.pad(down, ((0, n - down.shape[0]), (0, 0)))
    return np.ascontiguousarray(down[:n].T, dtype=np.float32)


def apply_soft_clipper(
    buf: AudioBuffer,
    *,
    ceiling_db: float = -0.9,
    oversample: int = 4,
    drive_db: float = 0.0,
) -> AudioBuffer:
    """Apply reflection-padded oversampled tanh soft-clipping to tame peaks without aliasing."""
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    data = buf.data
    if abs(float(drive_db)) > 1e-6:
        data = (data * np.float32(10.0 ** (float(drive_db) / 20.0))).astype(np.float32)
    os_factor = max(1, round(float(oversample)))
    cleaned = _oversampled_soft_clip(
        data, float(ceiling_db) - 0.25, oversample=os_factor, quality="VHQ"
    )
    return AudioBuffer(cleaned).pad_or_trim(buf.num_samples)


_ANY_EXPORT = Any
