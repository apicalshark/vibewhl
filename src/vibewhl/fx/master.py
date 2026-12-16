"""Iterative LUFS + 4x oversampled ITU-R BS.1770 true-peak mastering."""

from __future__ import annotations

import numpy as np
import pyloudnorm as pyln
import soxr
from pedalboard import BrickwallLimiter, Compressor, Gain, Pedalboard

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer


def measure_true_peak_dbtp(
    buf: AudioBuffer, oversample: int = 4, quality: str = "VHQ"
) -> float:
    """Compute oversampled true peak in dBTP using high-quality soxr interpolation."""
    if buf.num_samples == 0:
        return -np.inf
    frames_ch = buf.to_frames_channels()
    if oversample > 1:
        os_audio = soxr.resample(
            frames_ch,
            SAMPLE_RATE,
            SAMPLE_RATE * oversample,
            quality=quality,
        )
    else:
        os_audio = frames_ch
    peak = float(np.max(np.abs(os_audio)))
    if peak <= 1e-12:
        return -120.0
    return float(20.0 * np.log10(peak))


def master_bus(
    buf: AudioBuffer,
    *,
    target_lufs: float = -10.5,
    ceiling_dbtp: float = -1.0,
    tolerance_lufs: float = 0.15,
    max_iters: int = 12,
) -> AudioBuffer:
    """Master `buf` to `target_lufs` (±tolerance) while strictly enforcing `<= ceiling_dbtp`.

    Uses pedalboard.BrickwallLimiter(true_peak=True) inside a bracketed monotone solver
    (ADR 0003) and verifies the final output with 4x soxr oversampled true-peak measurement.
    """
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    meter = pyln.Meter(SAMPLE_RATE)
    initial_lufs = float(meter.integrated_loudness(buf.to_frames_channels()))
    if not np.isfinite(initial_lufs):
        return AudioBuffer(buf.data.copy())

    limiter_ceiling = ceiling_dbtp - 0.15

    def _apply(gain_db: float, ceil_db: float) -> tuple[AudioBuffer, float]:
        board = Pedalboard([
            Gain(gain_db=float(gain_db)),
            Compressor(threshold_db=-10.0, ratio=2.5, attack_ms=10.0, release_ms=80.0),
            BrickwallLimiter(
                ceiling_db=float(ceil_db),
                release_ms=80.0,
                lookahead_ms=5.0,
                true_peak=True,
            ),
        ])
        out = board(buf.data, SAMPLE_RATE).astype(np.float32)
        cand = AudioBuffer(out).pad_or_trim(buf.num_samples)
        tp = measure_true_peak_dbtp(cand, quality="LQ")
        if tp > ceiling_dbtp:
            cand = cand.apply_gain_db((ceiling_dbtp - 0.05) - tp)
        lufs = float(meter.integrated_loudness(cand.to_frames_channels()))
        return cand, lufs

    # Start at the linear gain estimate and bracket/bisect monotonically
    g = float(np.clip(target_lufs - initial_lufs, -36.0, 42.0))
    lo_g: float | None = None
    hi_g: float | None = None
    best_buf = buf
    best_err = float("inf")

    for _ in range(max_iters):
        cand, measured = _apply(g, limiter_ceiling)
        if not np.isfinite(measured):
            break

        err = target_lufs - measured
        if abs(err) < best_err:
            best_err = abs(err)
            best_buf = cand
        if abs(err) <= tolerance_lufs:
            break

        if err > 0:
            lo_g = g
            g = (lo_g + hi_g) * 0.5 if hi_g is not None else min(42.0, g + max(err * 2.0, 1.5))
        else:
            hi_g = g
            g = (lo_g + hi_g) * 0.5 if lo_g is not None else max(-36.0, g + min(err * 1.5, -1.5))

    # Final strict 4x oversampled true-peak safety trim
    tp = measure_true_peak_dbtp(best_buf)
    if tp > ceiling_dbtp:
        trim_db = (ceiling_dbtp - 0.05) - tp
        best_buf = best_buf.apply_gain_db(trim_db)

    return best_buf
