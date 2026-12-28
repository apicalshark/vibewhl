"""Parametric 3D binaural panning, image-source spatial room, and orbital motion FX.

Pure NumPy / lazy SciPy DSP operating on canonical 48 kHz stereo ``(2, N)`` float32
``AudioBuffer``s while respecting the 5-layer DAG (ADR 0010).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import fractional_delay_line, safe_sosfilt
from vibewhl.fx.validation import validate_range

_SPEED_OF_SOUND_MPS = 343.0
_SPATIAL_BLOCK_SIZE = 4096
_LN10_OVER_20 = np.float32(math.log(10.0) / 20.0)


def _validate_binaural_params(
    *,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    distance_m: float = 1.0,
    head_radius_m: float = 0.0875,
    mono_below_hz: float = 120.0,
    mix: float = 1.0,
) -> tuple[float, float, float, float, float, float]:
    az = validate_range(
        "azimuth_deg", azimuth_deg, min_value=-180.0, max_value=180.0, unit="deg"
    )
    el = validate_range(
        "elevation_deg", elevation_deg, min_value=-90.0, max_value=90.0, unit="deg"
    )
    dist = validate_range(
        "distance_m", distance_m, min_value=0.1, max_value=100.0, unit="m"
    )
    hr = validate_range(
        "head_radius_m", head_radius_m, min_value=0.04, max_value=0.2, unit="m"
    )
    mb = validate_range(
        "mono_below_hz", mono_below_hz, min_value=0.0, max_value=500.0, unit="Hz"
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
    return az, el, dist, hr, mb, m


def _woodworth_itd_samples(
    azimuth_rad: float | np.ndarray,
    elevation_rad: float | np.ndarray,
    head_radius_m: float,
) -> float | np.ndarray:
    """Woodworth spherical-head ITD in samples (positive => right ear leads)."""
    # Lateral angle projection: sin(theta) = sin(az) * cos(el)
    sin_lat = np.sin(azimuth_rad) * np.cos(elevation_rad)
    lat = np.arcsin(np.clip(sin_lat, -1.0, 1.0))
    tau_sec = (float(head_radius_m) / _SPEED_OF_SOUND_MPS) * (lat + np.sin(lat))
    return tau_sec * float(SAMPLE_RATE)


def _fractional_delay_1d(
    x: np.ndarray, delay_samples: float | np.ndarray
) -> np.ndarray:
    """Apply fractional-sample linear delay to 1-D audio with zero-allocation scalar slicing."""
    n = x.size
    if n == 0:
        return x.copy()
    if np.ndim(delay_samples) == 0:
        d = float(delay_samples)
        if d == 0.0:
            return x.copy()
        d_int = math.floor(d)
        d_frac = d - d_int
        out = np.zeros(n, dtype=x.dtype)
        # pos = idx - d = (idx - d_int - 1) + (1 - d_frac)
        # => (1 - d_frac) * x[idx - d_int] + d_frac * x[idx - d_int - 1]
        if d_frac == 0.0:
            dst_s = max(0, d_int)
            dst_e = min(n, n + d_int)
            if dst_s < dst_e:
                out[dst_s:dst_e] = x[dst_s - d_int : dst_e - d_int]
            return out
        w1 = 1.0 - d_frac
        dst_s1 = max(0, d_int)
        dst_e1 = min(n, n + d_int)
        if dst_s1 < dst_e1:
            out[dst_s1:dst_e1] = w1 * x[dst_s1 - d_int : dst_e1 - d_int]
        k0 = d_int + 1
        dst_s0 = max(0, k0)
        dst_e0 = min(n, n + k0)
        if dst_s0 < dst_e0:
            out[dst_s0:dst_e0] += d_frac * x[dst_s0 - k0 : dst_e0 - k0]
        return out

    return fractional_delay_line(x, delay_samples, output_dtype=np.float64)


def _biquad_shelf_or_peak_sos(
    kind: str,
    fc_hz: float,
    gain_db: float,
    q: float = 0.70710678,
) -> np.ndarray:
    """Compute a single RBJ biquad SOS row (1, 6) in float64."""
    fc = float(np.clip(fc_hz, 20.0, SAMPLE_RATE * 0.45))
    w0 = 2.0 * math.pi * fc / float(SAMPLE_RATE)
    cw = math.cos(w0)
    sw = math.sin(w0)
    a_amp = 10.0 ** (float(gain_db) / 40.0)
    q_val = max(0.1, float(q))

    if kind == "lowpass":
        alpha = sw / (2.0 * q_val)
        b0 = (1.0 - cw) * 0.5
        b1 = 1.0 - cw
        b2 = (1.0 - cw) * 0.5
        a0 = 1.0 + alpha
        a1 = -2.0 * cw
        a2 = 1.0 - alpha
    elif kind == "highshelf":
        alpha = (
            sw / 2.0 * math.sqrt((a_amp + 1.0 / a_amp) * (1.0 / q_val - 1.0) + 2.0)
            if q_val < 1.0
            else sw / (2.0 * q_val)
        )
        sq = 2.0 * math.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cw + sq)
        b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cw)
        b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cw - sq)
        a0 = (a_amp + 1.0) - (a_amp - 1.0) * cw + sq
        a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cw)
        a2 = (a_amp + 1.0) - (a_amp - 1.0) * cw - sq
    else:  # peak / notch
        alpha = sw / (2.0 * q_val)
        b0 = 1.0 + alpha * a_amp
        b1 = -2.0 * cw
        b2 = 1.0 - alpha * a_amp
        a0 = 1.0 + alpha / a_amp
        a1 = -2.0 * cw
        a2 = 1.0 - alpha / a_amp
    return np.array(
        [[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64
    )


def _binaural_static_spec(
    azimuth_deg: float,
    elevation_deg: float,
    distance_m: float,
    head_radius_m: float,
) -> tuple[float, float, np.ndarray | None, np.ndarray | None, int, float, float]:
    """Return ``(delay_l, delay_r, sos_common, sos_sh, sh_side, scale_l, scale_r)``."""
    az_rad = math.radians(azimuth_deg)
    el_rad = math.radians(elevation_deg)
    sin_lat = math.sin(az_rad) * math.cos(el_rad)
    cos_az = math.cos(az_rad) * math.cos(el_rad)
    sin_el = math.sin(el_rad)
    dist = max(0.1, float(distance_m))
    dist_gain = 1.0 / max(1.0, dist)

    sos_list: list[np.ndarray] = []
    if dist > 1.5:
        air_fc = float(
            np.clip(20000.0 * math.exp(-0.045 * (dist - 1.0)), 1800.0, 20000.0)
        )
        sos_list.append(_biquad_shelf_or_peak_sos("lowpass", air_fc, 0.0, q=0.70710678))
    if cos_az < 0.0:
        sos_list.append(
            _biquad_shelf_or_peak_sos("highshelf", 3800.0, -4.5 * (-cos_az), q=0.707)
        )
    notch_hz = 7500.0 + 2500.0 * sin_el
    notch_db = -5.0 * (1.0 - 0.5 * abs(sin_el))
    if abs(elevation_deg) > 1.0 or cos_az < 0.0:
        sos_list.append(_biquad_shelf_or_peak_sos("peak", notch_hz, notch_db, q=3.5))
    if sin_el > 0.05:
        sos_list.append(_biquad_shelf_or_peak_sos("peak", 8200.0, 3.5 * sin_el, q=2.2))
    sos_common = np.vstack(sos_list) if sos_list else None

    itd = float(_woodworth_itd_samples(az_rad, el_rad, head_radius_m))
    ild_db = 6.0 * abs(sin_lat)
    hf_shadow_db = -8.5 * abs(sin_lat)
    sos_sh = (
        _biquad_shelf_or_peak_sos("highshelf", 1200.0, hf_shadow_db, q=0.707)
        if abs(sin_lat) > 1e-4
        else None
    )
    if sin_lat > 1e-4:
        g_l, g_r, sh_side = (
            10.0 ** (-ild_db / 20.0),
            10.0 ** (min(2.5, 0.25 * ild_db) / 20.0),
            0,
        )
    elif sin_lat < -1e-4:
        g_l, g_r, sh_side = (
            10.0 ** (min(2.5, 0.25 * ild_db) / 20.0),
            10.0 ** (-ild_db / 20.0),
            1,
        )
    else:
        g_l, g_r, sh_side = 1.0, 1.0, -1
    return (
        max(0.0, itd),
        max(0.0, -itd),
        sos_common,
        sos_sh,
        sh_side,
        dist_gain * g_l,
        dist_gain * g_r,
    )


def _apply_binaural_static(
    mono: np.ndarray,
    *,
    azimuth_deg: float,
    elevation_deg: float,
    distance_m: float,
    head_radius_m: float,
) -> np.ndarray:
    """Spatialize a 1-D mono float64 signal at a static 3D position -> (2, N) float64."""
    delay_l, delay_r, sos_common, sos_sh, sh_side, scale_l, scale_r = (
        _binaural_static_spec(azimuth_deg, elevation_deg, distance_m, head_radius_m)
    )
    src = safe_sosfilt(sos_common, mono, axis=0) if sos_common is not None else mono
    sig_l = (
        _fractional_delay_1d(src, delay_l) if delay_l > 1e-6 else src.copy()
    ) * scale_l
    sig_r = (
        _fractional_delay_1d(src, delay_r) if delay_r > 1e-6 else src.copy()
    ) * scale_r
    if sh_side == 0 and sos_sh is not None:
        sig_l = safe_sosfilt(sos_sh, sig_l, axis=0)
    elif sh_side == 1 and sos_sh is not None:
        sig_r = safe_sosfilt(sos_sh, sig_r, axis=0)
    return np.vstack([sig_l, sig_r])


def _apply_mono_below_split(
    dry: np.ndarray,
    wet: np.ndarray,
    mono_below_hz: float,
    *,
    dist_gain: float = 1.0,
    midpoint_delay_samples: float = 0.0,
) -> np.ndarray:
    """Keep sub-bass below ``mono_below_hz`` centered, distance-attenuated, and ITD-midpoint aligned."""
    if mono_below_hz <= 0.0 or dry.shape[1] < 16:
        return wet
    from scipy import signal

    fc = float(np.clip(mono_below_hz, 20.0, 500.0))
    sos_lp = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    sos_hp = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
    lr4_lp = np.vstack((sos_lp, sos_lp))
    lr4_hp = np.vstack((sos_hp, sos_hp))
    dry_mono = 0.5 * (dry[0] + dry[1]) * float(dist_gain)
    if midpoint_delay_samples > 1e-6:
        dry_mono = _fractional_delay_1d(dry_mono, midpoint_delay_samples)
    low = safe_sosfilt(lr4_lp, dry_mono, axis=0)
    high = safe_sosfilt(lr4_hp, wet, axis=1)
    return high + low[None, :]


def binaural_pan(
    buf: AudioBuffer,
    *,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    distance_m: float = 1.0,
    head_radius_m: float = 0.0875,
    mono_below_hz: float = 120.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Parametric 3D binaural panner with ITD, spherical head-shadow ILD, pinna cues, and air absorption."""
    az, el, dist, hr, mb, m = _validate_binaural_params(
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        distance_m=distance_m,
        head_radius_m=head_radius_m,
        mono_below_hz=mono_below_hz,
        mix=mix,
    )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    mono = 0.5 * (dry[0] + dry[1])
    wet = _apply_binaural_static(
        mono,
        azimuth_deg=az,
        elevation_deg=el,
        distance_m=dist,
        head_radius_m=hr,
    )
    dist_gain = 1.0 / max(1.0, float(dist))
    itd = float(_woodworth_itd_samples(math.radians(az), math.radians(el), hr))
    mid_delay = 0.5 * abs(itd)
    wet = _apply_mono_below_split(
        dry,
        wet,
        mb,
        dist_gain=dist_gain,
        midpoint_delay_samples=mid_delay,
    )
    if m < 1.0 and mid_delay > 1e-6:
        dry_aligned = np.vstack(
            [
                _fractional_delay_1d(dry[0], mid_delay),
                _fractional_delay_1d(dry[1], mid_delay),
            ]
        )
        out = (1.0 - m) * dry_aligned + m * wet
    else:
        out = (1.0 - m) * dry + m * wet
    return AudioBuffer(out.astype(np.float32))


def _binaural_pan_chunked(
    buf: AudioBuffer,
    *,
    azimuth_curve: np.ndarray | None = None,
    elevation_curve: np.ndarray | None = None,
    distance_curve: np.ndarray | None = None,
    orbit_params: tuple[float, float, float, float, float, float, float] | None = None,
    head_radius_m: float = 0.0875,
    mono_below_hz: float = 120.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Cache-sized float32 block processor with continuous float64 filter state and delay tail."""
    n = buf.num_samples
    if n == 0:
        return AudioBuffer.silence(0)
    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())
    m32 = np.float32(m)
    dry_m32 = np.float32(1.0 - m)

    dry_f32 = buf.data
    out = np.empty((2, n), dtype=np.float32)

    sos_dark = _biquad_shelf_or_peak_sos("highshelf", 1800.0, -10.0, q=0.707)
    sos_sh = _biquad_shelf_or_peak_sos("highshelf", 1200.0, -8.5, q=0.707)
    zi_dark = np.zeros((sos_dark.shape[0], 2), dtype=np.float64)
    zi_sh = np.zeros((sos_sh.shape[0], 2, 2), dtype=np.float64)

    use_mono_below = mono_below_hz > 0.0 and n >= 16
    if use_mono_below:
        from scipy import signal

        fc = float(np.clip(mono_below_hz, 20.0, 500.0))
        sos_lp = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        sos_hp = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
        lr4_lp = np.vstack((sos_lp, sos_lp))
        lr4_hp = np.vstack((sos_hp, sos_hp))
        zi_lp = np.zeros((lr4_lp.shape[0], 2), dtype=np.float64)
        zi_hp = np.zeros((lr4_hp.shape[0], 2, 2), dtype=np.float64)
    else:
        lr4_lp = None
        lr4_hp = None
        zi_lp = None
        zi_hp = None

    hr_scale = np.float32(
        (float(head_radius_m) / _SPEED_OF_SOUND_MPS) * float(SAMPLE_RATE)
    )
    max_itd = (
        math.ceil(
            (float(head_radius_m) / _SPEED_OF_SOUND_MPS)
            * (math.pi * 0.5 + 1.0)
            * float(SAMPLE_RATE)
        )
        + 2
    )
    src_hist = np.zeros(max_itd, dtype=np.float32)
    mono_hist = np.zeros(max_itd, dtype=np.float32) if use_mono_below else None
    dry_hist = np.zeros((2, max_itd), dtype=np.float32) if m < 1.0 else None
    blk_idx_full = np.arange(_SPATIAL_BLOCK_SIZE, dtype=np.float32)
    deg2rad32 = np.float32(math.pi / 180.0)
    f32_zero = np.float32(0.0)
    f32_one = np.float32(1.0)
    inv_sr = 1.0 / float(SAMPLE_RATE)

    for start in range(0, n, _SPATIAL_BLOCK_SIZE):
        stop = min(start + _SPATIAL_BLOCK_SIZE, n)
        blen = stop - start
        dry_blk = dry_f32[:, start:stop]
        mono_blk = np.float32(0.5) * (dry_blk[0] + dry_blk[1])

        if orbit_params is not None:
            omega, phase_rad, rx, ry, el_base, el_depth, _unused = orbit_params
            t_blk = (start + np.arange(blen, dtype=np.float64)) * inv_sr
            theta = (omega * t_blk + phase_rad).astype(np.float32)
            sin_th = np.sin(theta)
            cos_th = np.cos(theta)
            x_orb = np.float32(rx) * sin_th
            y_orb = np.float32(ry) * cos_th
            az_rad = np.arctan2(x_orb, y_orb)
            el_deg = np.clip(
                np.float32(el_base) + np.float32(el_depth) * sin_th,
                np.float32(-90.0),
                np.float32(90.0),
            )
            el_rad = el_deg * deg2rad32
            dist = np.clip(
                np.sqrt(x_orb * x_orb + y_orb * y_orb),
                np.float32(0.1),
                np.float32(100.0),
            )
        else:
            assert (
                azimuth_curve is not None
                and elevation_curve is not None
                and distance_curve is not None
            )
            az_rad = (
                np.clip(
                    np.asarray(azimuth_curve[start:stop], dtype=np.float32),
                    np.float32(-180.0),
                    np.float32(180.0),
                )
                * deg2rad32
            )
            el_rad = (
                np.clip(
                    np.asarray(elevation_curve[start:stop], dtype=np.float32),
                    np.float32(-90.0),
                    np.float32(90.0),
                )
                * deg2rad32
            )
            dist = np.clip(
                np.asarray(distance_curve[start:stop], dtype=np.float32),
                np.float32(0.1),
                np.float32(100.0),
            )

        cos_el = np.cos(el_rad)
        sin_lat = np.sin(az_rad) * cos_el
        cos_az = np.cos(az_rad) * cos_el

        dist_gain = f32_one / np.maximum(f32_one, dist)
        dark_mono_64, zi_dark = safe_sosfilt(sos_dark, mono_blk, axis=0, zi=zi_dark)
        dark_mono = dark_mono_64.astype(np.float32, copy=False)

        air_dark = np.clip(
            f32_one - np.exp(np.float32(-0.08) * np.maximum(f32_zero, dist - f32_one)),
            f32_zero,
            np.float32(0.85),
        )
        rear_dark = np.clip(cos_az * np.float32(-0.45), f32_zero, np.float32(0.45))
        dark_blend = np.clip(air_dark + rear_dark, f32_zero, np.float32(0.9))
        src_blk = (
            (f32_one - dark_blend) * mono_blk + dark_blend * dark_mono
        ) * dist_gain

        # Continuous Woodworth ITD with history tail across block boundaries
        lat = np.arcsin(np.clip(sin_lat, np.float32(-1.0), f32_one))
        itd = hr_scale * (lat + np.sin(lat))
        delay_l = np.maximum(f32_zero, itd)
        delay_r = np.maximum(f32_zero, -itd)

        src_ext = np.empty(max_itd + blen, dtype=np.float32)
        src_ext[:max_itd] = src_hist
        src_ext[max_itd:] = src_blk
        src_hist[:] = src_ext[-max_itd:]

        base_pos = blk_idx_full[:blen] + np.float32(max_itd)
        max_idx = max_itd + blen - 1

        pos_l = base_pos - delay_l
        i0_l = np.floor(pos_l).astype(np.int32)
        frac_l = pos_l - i0_l
        i0_l_c = np.clip(i0_l, 0, max_idx)
        i1_l_c = np.clip(i0_l + 1, 0, max_idx)
        sig_l = (f32_one - frac_l) * src_ext[i0_l_c] + frac_l * src_ext[i1_l_c]

        pos_r = base_pos - delay_r
        i0_r = np.floor(pos_r).astype(np.int32)
        frac_r = pos_r - i0_r
        i0_r_c = np.clip(i0_r, 0, max_idx)
        i1_r_c = np.clip(i0_r + 1, 0, max_idx)
        sig_r = (f32_one - frac_r) * src_ext[i0_r_c] + frac_r * src_ext[i1_r_c]

        sig_lr = np.empty((2, blen), dtype=np.float32)
        sig_lr[0] = sig_l
        sig_lr[1] = sig_r

        # Batched 2-channel head-shadow shelf filter
        sig_sh_64, zi_sh = safe_sosfilt(sos_sh, sig_lr, axis=1, zi=zi_sh)
        sig_sh = sig_sh_64.astype(np.float32, copy=False)

        shadow_l = np.clip(sin_lat, f32_zero, f32_one)
        shadow_r = np.clip(-sin_lat, f32_zero, f32_one)
        gain_l = np.exp(
            (np.float32(-6.0) * shadow_l + np.float32(1.5) * shadow_r) * _LN10_OVER_20
        )
        gain_r = np.exp(
            (np.float32(-6.0) * shadow_r + np.float32(1.5) * shadow_l) * _LN10_OVER_20
        )
        sig_lr[0] = ((f32_one - shadow_l) * sig_lr[0] + shadow_l * sig_sh[0]) * gain_l
        sig_lr[1] = ((f32_one - shadow_r) * sig_lr[1] + shadow_r * sig_sh[1]) * gain_r

        mid_delay = np.float32(0.5) * np.abs(itd)
        if use_mono_below or m < 1.0:
            pos_mid = base_pos - mid_delay
            i0_m = np.floor(pos_mid).astype(np.int32)
            frac_m = pos_mid - i0_m
            i0_m_c = np.clip(i0_m, 0, max_idx)
            i1_m_c = np.clip(i0_m + 1, 0, max_idx)

        if use_mono_below:
            assert (
                lr4_lp is not None
                and lr4_hp is not None
                and zi_lp is not None
                and zi_hp is not None
                and mono_hist is not None
            )
            mono_att = mono_blk * dist_gain
            mono_ext = np.empty(max_itd + blen, dtype=np.float32)
            mono_ext[:max_itd] = mono_hist
            mono_ext[max_itd:] = mono_att
            mono_hist[:] = mono_ext[-max_itd:]
            mono_delayed = (f32_one - frac_m) * mono_ext[i0_m_c] + frac_m * mono_ext[
                i1_m_c
            ]
            low_64, zi_lp = safe_sosfilt(lr4_lp, mono_delayed, axis=0, zi=zi_lp)
            high_64, zi_hp = safe_sosfilt(lr4_hp, sig_lr, axis=1, zi=zi_hp)
            wet_blk = (high_64 + low_64[None, :]).astype(np.float32, copy=False)
        else:
            wet_blk = sig_lr

        if m >= 1.0:
            out[:, start:stop] = wet_blk
        else:
            assert dry_hist is not None
            dry_ext = np.empty((2, max_itd + blen), dtype=np.float32)
            dry_ext[:, :max_itd] = dry_hist
            dry_ext[:, max_itd:] = dry_blk
            dry_hist[:] = dry_ext[:, -max_itd:]
            dry_aligned_l = (f32_one - frac_m) * dry_ext[0, i0_m_c] + frac_m * dry_ext[
                0, i1_m_c
            ]
            dry_aligned_r = (f32_one - frac_m) * dry_ext[1, i0_m_c] + frac_m * dry_ext[
                1, i1_m_c
            ]
            out[0, start:stop] = dry_m32 * dry_aligned_l + m32 * wet_blk[0]
            out[1, start:stop] = dry_m32 * dry_aligned_r + m32 * wet_blk[1]

    return AudioBuffer(out)


def _binaural_pan_modulated(
    buf: AudioBuffer,
    *,
    azimuth_curve: np.ndarray,
    elevation_curve: np.ndarray,
    distance_curve: np.ndarray,
    head_radius_m: float = 0.0875,
    mono_below_hz: float = 120.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Click-free per-sample modulated binaural panner for ``FXChain.modulate_param`` and ``binaural_orbit``."""
    return _binaural_pan_chunked(
        buf,
        azimuth_curve=azimuth_curve,
        elevation_curve=elevation_curve,
        distance_curve=distance_curve,
        head_radius_m=head_radius_m,
        mono_below_hz=mono_below_hz,
        mix=mix,
    )


def spatial_room(
    buf: AudioBuffer,
    *,
    room_dims_m: Sequence[float] = (6.0, 4.5, 3.0),
    source_pos_m: Sequence[float] = (3.5, 3.0, 1.6),
    listener_pos_m: Sequence[float] = (3.0, 1.5, 1.5),
    absorption: float = 0.35,
    head_radius_m: float = 0.0875,
    mono_below_hz: float = 120.0,
    mix: float = 0.5,
) -> AudioBuffer:
    """First-order image-source 3D room spatializer rendered through the binaural engine."""
    dims = tuple(float(v) for v in room_dims_m)
    src_p = tuple(float(v) for v in source_pos_m)
    lis_p = tuple(float(v) for v in listener_pos_m)
    if len(dims) != 3 or any(not math.isfinite(d) or d <= 0.5 for d in dims):
        raise ValueError(
            f"room_dims_m must be 3 finite floats > 0.5 m, got {room_dims_m!r}"
        )
    if len(src_p) != 3 or len(lis_p) != 3:
        raise ValueError(
            "source_pos_m and listener_pos_m must be 3-element (x, y, z) coordinates"
        )
    abs_val = validate_range("absorption", absorption, min_value=0.05, max_value=0.98)
    hr = validate_range(
        "head_radius_m", head_radius_m, min_value=0.04, max_value=0.2, unit="m"
    )
    mb = validate_range(
        "mono_below_hz", mono_below_hz, min_value=0.0, max_value=500.0, unit="Hz"
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)

    if buf.num_samples == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = np.ascontiguousarray(buf.data, dtype=np.float32)
    mono = np.float32(0.5) * (dry[0] + dry[1])
    n = buf.num_samples
    lx, ly, lz = dims
    sx, sy, sz = src_p
    rx, ry, rz = lis_p

    # Direct path + 6 first-order mirror images (left/right, front/back, floor/ceiling)
    refl_gain = math.sqrt(max(0.0, 1.0 - abs_val))
    sources: list[tuple[tuple[float, float, float], float]] = [
        ((sx, sy, sz), 1.0),
        ((-sx, sy, sz), refl_gain),
        ((2.0 * lx - sx, sy, sz), refl_gain),
        ((sx, -sy, sz), refl_gain),
        ((sx, 2.0 * ly - sy, sz), refl_gain),
        ((sx, sy, -sz), refl_gain),
        ((sx, sy, 2.0 * lz - sz), refl_gain),
    ]

    direct_dist = max(0.1, math.dist(src_p, lis_p))
    direct_gain = 1.0 / max(1.0, direct_dist)
    direct_mid_delay = 0.0
    total_energy = 0.0

    # Precompute static per-image-source geometry, delays, gains, and SOS filters
    src_specs: list[dict[str, Any]] = []
    for idx_src, (pos, gain) in enumerate(sources):
        dx, dy, dz = pos[0] - rx, pos[1] - ry, pos[2] - rz
        dist = max(0.1, math.sqrt(dx * dx + dy * dy + dz * dz))
        horiz = math.sqrt(dx * dx + dy * dy)
        az_deg = math.degrees(math.atan2(dx, dy))
        el_deg = math.degrees(math.atan2(dz, max(1e-9, horiz)))
        itd_l, itd_r, sos_common, sos_sh, sh_side, sl, sr_g = _binaural_static_spec(
            az_deg, el_deg, dist, hr
        )
        if idx_src == 0:
            direct_mid_delay = 0.5 * max(itd_l, itd_r)
        eff_g = gain / max(1.0, dist)
        total_energy += eff_g * eff_g
        delay_samps = max(
            0.0, (dist - direct_dist) / _SPEED_OF_SOUND_MPS * float(SAMPLE_RATE)
        )
        src_specs.append(
            {
                "delay_l": delay_samps + itd_l,
                "delay_r": delay_samps + itd_r,
                "sos_common": sos_common,
                "zi_lr": np.zeros((sos_common.shape[0], 2, 2), dtype=np.float64)
                if sos_common is not None
                else None,
                "sos_sh": sos_sh,
                "zi_sh": np.zeros((1, 2), dtype=np.float64)
                if sos_sh is not None
                else None,
                "sh_side": sh_side,
                "scale_l": gain * sl,
                "scale_r": gain * sr_g,
            }
        )

    rms_norm = direct_gain / math.sqrt(total_energy) if total_energy > 1e-12 else 1.0

    def _read_delayed_chunk(
        c0: int, c_len: int, delay: float, buf_out: np.ndarray
    ) -> None:
        buf_out.fill(0.0)
        d_int = math.floor(delay)
        d_frac = delay - d_int
        s1_src = max(0, c0 - d_int)
        s1_dst = max(0, d_int - c0)
        copy_len = min(c_len - s1_dst, n - s1_src)
        if copy_len > 0:
            if d_frac == 0.0:
                buf_out[s1_dst : s1_dst + copy_len] = mono[s1_src : s1_src + copy_len]
                return
            buf_out[s1_dst : s1_dst + copy_len] = (
                np.float32(1.0 - d_frac) * mono[s1_src : s1_src + copy_len]
            )
        k0 = d_int + 1
        s0_src = max(0, c0 - k0)
        s0_dst = max(0, k0 - c0)
        copy_len0 = min(c_len - s0_dst, n - s0_src)
        if copy_len0 > 0:
            buf_out[s0_dst : s0_dst + copy_len0] += (
                np.float32(d_frac) * mono[s0_src : s0_src + copy_len0]
            )

    # Chunked float32 accumulation with batched stereo SOS filtering across chunks
    chunk_sz = 32768
    accum = np.zeros((2, n), dtype=np.float32)
    pair_buf = np.empty((2, chunk_sz), dtype=np.float32)
    for c0 in range(0, n, chunk_sz):
        c1 = min(n, c0 + chunk_sz)
        c_len = c1 - c0
        pair = pair_buf[:, :c_len]
        acc_c = np.zeros((2, c_len), dtype=np.float32)
        for sp in src_specs:
            _read_delayed_chunk(c0, c_len, sp["delay_l"], pair[0])
            _read_delayed_chunk(c0, c_len, sp["delay_r"], pair[1])
            sig_lr = pair.astype(np.float64)
            if sp["sos_common"] is not None:
                sig_lr, sp["zi_lr"] = safe_sosfilt(
                    sp["sos_common"], sig_lr, axis=1, zi=sp["zi_lr"]
                )
            sh_side = sp["sh_side"]
            if sh_side >= 0 and sp["sos_sh"] is not None:
                sig_lr[sh_side], sp["zi_sh"] = safe_sosfilt(
                    sp["sos_sh"], sig_lr[sh_side], axis=0, zi=sp["zi_sh"]
                )
            acc_c[0] += (sig_lr[0] * (sp["scale_l"] * rms_norm)).astype(np.float32)
            acc_c[1] += (sig_lr[1] * (sp["scale_r"] * rms_norm)).astype(np.float32)
        accum[:, c0:c1] = acc_c

    if mb > 0.0 and n >= 16:
        from scipy import signal

        fc = float(np.clip(mb, 20.0, 500.0))
        sos_lp = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        sos_hp = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
        lr4_lp = np.vstack((sos_lp, sos_lp))
        lr4_hp = np.vstack((sos_hp, sos_hp))
        zi_lp = np.zeros((lr4_lp.shape[0], 2), dtype=np.float64)
        zi_hp = np.zeros((lr4_hp.shape[0], 2, 2), dtype=np.float64)
        for c0 in range(0, n, chunk_sz):
            c1 = min(n, c0 + chunk_sz)
            c_len = c1 - c0
            if direct_mid_delay > 1e-6:
                _read_delayed_chunk(c0, c_len, direct_mid_delay, pair_buf[0, :c_len])
                dm = pair_buf[0, :c_len].astype(np.float64) * float(direct_gain)
            else:
                dm = mono[c0:c1].astype(np.float64) * float(direct_gain)
            low_c, zi_lp = safe_sosfilt(lr4_lp, dm, axis=0, zi=zi_lp)
            high_c, zi_hp = safe_sosfilt(
                lr4_hp, accum[:, c0:c1].astype(np.float64), axis=1, zi=zi_hp
            )
            accum[:, c0:c1] = (high_c + low_c[None, :]).astype(np.float32)

    if m >= 1.0 - 1e-6:
        return AudioBuffer(accum)
    out = (np.float32(1.0 - m) * dry + np.float32(m) * accum).astype(
        np.float32, copy=False
    )
    return AudioBuffer(out)


def binaural_orbit(
    buf: AudioBuffer,
    *,
    rate_hz: float | None = None,
    bpm: float | None = None,
    bars_per_orbit: float = 2.0,
    radius_x_m: float = 1.5,
    radius_y_m: float = 1.5,
    elevation_deg: float = 0.0,
    elevation_depth_deg: float = 0.0,
    phase_deg: float = 0.0,
    direction: float = 1.0,
    head_radius_m: float = 0.0875,
    mono_below_hz: float = 120.0,
    mix: float = 1.0,
) -> AudioBuffer:
    """Tempo-synced or Hz-based 3D circular/elliptical binaural orbital motion."""
    if rate_hz is not None:
        freq = validate_range(
            "rate_hz", rate_hz, min_value=0.001, max_value=20.0, unit="Hz"
        )
    else:
        bpm_val = validate_range(
            "bpm", 120.0 if bpm is None else bpm, min_value=20.0, max_value=400.0
        )
        bars_val = validate_range(
            "bars_per_orbit", bars_per_orbit, min_value=0.0625, max_value=64.0
        )
        orbit_sec = bars_val * 4.0 * (60.0 / bpm_val)
        freq = 1.0 / orbit_sec
    rx = validate_range(
        "radius_x_m", radius_x_m, min_value=0.1, max_value=50.0, unit="m"
    )
    ry = validate_range(
        "radius_y_m", radius_y_m, min_value=0.1, max_value=50.0, unit="m"
    )
    el_base = validate_range(
        "elevation_deg", elevation_deg, min_value=-90.0, max_value=90.0, unit="deg"
    )
    el_depth = validate_range(
        "elevation_depth_deg",
        elevation_depth_deg,
        min_value=0.0,
        max_value=90.0,
        unit="deg",
    )
    hr = validate_range(
        "head_radius_m", head_radius_m, min_value=0.04, max_value=0.2, unit="m"
    )
    mb = validate_range(
        "mono_below_hz", mono_below_hz, min_value=0.0, max_value=500.0, unit="Hz"
    )
    m = validate_range("mix", mix, min_value=0.0, max_value=1.0)
    sign = -1.0 if float(direction) < 0.0 else 1.0

    n = buf.num_samples
    if n == 0:
        return AudioBuffer.silence(0)
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    omega = sign * 2.0 * math.pi * freq
    phase_rad = math.radians(float(phase_deg))
    return _binaural_pan_chunked(
        buf,
        orbit_params=(omega, phase_rad, rx, ry, el_base, el_depth, 0.0),
        head_radius_m=hr,
        mono_below_hz=mb,
        mix=m,
    )


__all__ = [
    "binaural_orbit",
    "binaural_pan",
    "spatial_room",
]
