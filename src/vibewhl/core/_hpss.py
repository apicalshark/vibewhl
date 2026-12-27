"""Shared 2x-decimated float32 HPSS helpers for stems and transcription."""

from __future__ import annotations

import numpy as np

from vibewhl.core._denormal import _get_jit_kernel


def _upsample_2x_f32(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Fast separable 2x linear upsample in float32."""
    h_ds, w_ds = arr.shape
    out_w = min(target_w, w_ds * 2)
    tmp = np.empty((h_ds, target_w), dtype=np.float32)
    tmp[:, 0:out_w:2] = arr[:, : (out_w + 1) // 2]
    if out_w > 1:
        n_mid = out_w // 2
        if n_mid > 1:
            tmp[:, 1 : 2 * n_mid - 1 : 2] = np.float32(0.5) * (
                arr[:, : n_mid - 1] + arr[:, 1:n_mid]
            )
        tmp[:, 2 * n_mid - 1] = arr[:, min(n_mid - 1, w_ds - 1)]
    if target_w > out_w:
        tmp[:, out_w:] = tmp[:, out_w - 1 : out_w]

    out_h = min(target_h, h_ds * 2)
    out = np.empty((target_h, target_w), dtype=np.float32)
    out[0:out_h:2, :] = tmp[: (out_h + 1) // 2, :]
    if out_h > 1:
        n_mid_h = out_h // 2
        if n_mid_h > 1:
            out[1 : 2 * n_mid_h - 1 : 2, :] = np.float32(0.5) * (
                tmp[: n_mid_h - 1, :] + tmp[1:n_mid_h, :]
            )
        out[2 * n_mid_h - 1, :] = tmp[min(n_mid_h - 1, h_ds - 1), :]
    if target_h > out_h:
        out[out_h:, :] = out[out_h - 1 : out_h, :]
    return out


def _median_filter_1d_axis1_kernel(x: np.ndarray, k: int) -> np.ndarray:
    """Reflect-padded 1D sliding median along axis 1 (lazily Numba-compiled)."""
    rows, cols = x.shape
    out = np.empty((rows, cols), dtype=np.float32)
    half = k // 2
    buf = np.empty(k, dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            for j in range(k):
                p = c + j - half
                if cols <= 1:
                    p = 0
                else:
                    while p < 0 or p >= cols:
                        if p < 0:
                            p = -p - 1
                        if p >= cols:
                            p = 2 * cols - 1 - p
                val = x[r, p]
                # Insertion sort into buf[0..j]
                pos = j
                while pos > 0 and buf[pos - 1] > val:
                    buf[pos] = buf[pos - 1]
                    pos -= 1
                buf[pos] = val
            out[r, c] = buf[half]
    return out


def _median_filter_1d_axis1_f32(x: np.ndarray, k: int) -> np.ndarray:
    """Fast reflect-padded 1D median along axis 1 for float32 2D arrays."""
    x_c = np.ascontiguousarray(x, dtype=np.float32)
    if k <= 1 or x_c.shape[1] <= 1:
        return x_c.copy()
    kernel = _get_jit_kernel(_median_filter_1d_axis1_kernel)
    if kernel is not _median_filter_1d_axis1_kernel:
        return np.asarray(kernel(x_c, int(k)), dtype=np.float32)
    # Fast vectorized NumPy fallback when Numba is unavailable
    half = k // 2
    padded = np.pad(x_c, ((0, 0), (half, half)), mode="symmetric")
    win = np.lib.stride_tricks.sliding_window_view(padded, k, axis=1)
    return np.partition(win, half, axis=-1)[..., half].astype(np.float32, copy=False)


def _fast_hpss_f32(mag: np.ndarray, kernel: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute float32 harmonic & percussive median magnitudes, 2x-pooled for large grids.

    ``mag`` has shape ``(n_frames, n_bins)`` (time axis 0, frequency axis 1).
    """
    n_frames, n_bins = mag.shape
    k = max(3, int(kernel) | 1)
    if n_frames >= 32 and n_bins >= 64 and k >= 5:
        t_ds = n_frames // 2
        f_ds = n_bins // 2
        mag_ds = np.float32(0.25) * (
            mag[0 : 2 * t_ds : 2, 0 : 2 * f_ds : 2]
            + mag[1 : 2 * t_ds : 2, 0 : 2 * f_ds : 2]
            + mag[0 : 2 * t_ds : 2, 1 : 2 * f_ds : 2]
            + mag[1 : 2 * t_ds : 2, 1 : 2 * f_ds : 2]
        )
        k_ds = max(3, (k // 2) | 1)
        harm_ds = np.ascontiguousarray(
            _median_filter_1d_axis1_f32(mag_ds.T, k_ds).T, dtype=np.float32
        )
        perc_ds = _median_filter_1d_axis1_f32(mag_ds, k_ds)
        return (
            _upsample_2x_f32(harm_ds, n_frames, n_bins),
            _upsample_2x_f32(perc_ds, n_frames, n_bins),
        )
    harm = np.ascontiguousarray(
        _median_filter_1d_axis1_f32(mag.T, k).T, dtype=np.float32
    )
    perc = _median_filter_1d_axis1_f32(mag, k)
    return harm, perc


def hpss_spectrogram_f32(
    stft_mag: np.ndarray,
    *,
    kernel_size: int = 31,
    power: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Decimated float32 spectrogram HPSS on ``(n_bins, n_frames)`` magnitude arrays."""
    mag = np.ascontiguousarray(stft_mag, dtype=np.float32)
    if mag.ndim != 2 or mag.shape[0] == 0 or mag.shape[1] == 0:
        return mag.copy(), np.zeros_like(mag)
    harm_med, perc_med = _fast_hpss_f32(
        np.ascontiguousarray(mag.T, dtype=np.float32), kernel=int(kernel_size)
    )
    h_m = harm_med.T
    p_m = perc_med.T
    if power == 2.0:
        h_p = h_m * h_m
        p_p = p_m * p_m
    else:
        p_val = np.float32(power)
        h_p = np.power(np.maximum(h_m, np.float32(0.0)), p_val)
        p_p = np.power(np.maximum(p_m, np.float32(0.0)), p_val)
    denom = h_p + p_p + np.float32(1e-10)
    s_harm = (mag * (h_p / denom)).astype(np.float32, copy=False)
    s_perc = (mag * (p_p / denom)).astype(np.float32, copy=False)
    return s_harm, s_perc
