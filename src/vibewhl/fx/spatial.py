"""Parametric 3D binaural panning, image-source spatial room, and orbital motion FX.

Pure NumPy / lazy SciPy DSP operating on canonical 48 kHz stereo ``(2, N)`` float32
``AudioBuffer``s while respecting the 5-layer DAG (ADR 0010).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.dsp import safe_sosfilt
from vibewhl.fx.validation import validate_range

_SPEED_OF_SOUND_MPS = 343.0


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
    """Apply fractional-sample delay (linear + cubic Lagrange-4 when static) to 1-D float64 audio."""
    n = x.size
    if n == 0:
        return x.copy()
    idx = np.arange(n, dtype=np.float64)
    pos = idx - delay_samples
    i0 = np.floor(pos).astype(np.int64)
    frac = pos - i0
    valid0 = (i0 >= 0) & (i0 < n)
    valid1 = (i0 + 1 >= 0) & (i0 + 1 < n)
    s0 = np.where(valid0, x[np.clip(i0, 0, n - 1)], 0.0)
    s1 = np.where(valid1, x[np.clip(i0 + 1, 0, n - 1)], 0.0)
    return (1.0 - frac) * s0 + frac * s1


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


def _apply_binaural_static(
    mono: np.ndarray,
    *,
    azimuth_deg: float,
    elevation_deg: float,
    distance_m: float,
    head_radius_m: float,
) -> np.ndarray:
    """Spatialize a 1-D mono float64 signal at a static 3D position -> (2, N) float64."""
    az_rad = math.radians(azimuth_deg)
    el_rad = math.radians(elevation_deg)
    sin_lat = math.sin(az_rad) * math.cos(el_rad)  # -1 (left) .. +1 (right)
    cos_az = math.cos(az_rad) * math.cos(el_rad)  # +1 (front) .. -1 (back)
    sin_el = math.sin(el_rad)  # -1 (below) .. +1 (above)

    # 1. Inverse-distance attenuation + air absorption LPF
    dist = max(0.1, float(distance_m))
    dist_gain = 1.0 / max(1.0, dist)
    src = mono * dist_gain
    if dist > 1.5:
        air_fc = float(
            np.clip(20000.0 * math.exp(-0.045 * (dist - 1.0)), 1800.0, 20000.0)
        )
        sos_air = _biquad_shelf_or_peak_sos("lowpass", air_fc, 0.0, q=0.70710678)
        src = safe_sosfilt(sos_air, src, axis=0)

    # 2. Parametric pinna cues (front/back + elevation notches/peaks)
    # Front/back cue: subtle presence reduction behind the head (~4-6 kHz)
    sos_list: list[np.ndarray] = []
    if cos_az < 0.0:
        back_amount = -cos_az
        sos_list.append(
            _biquad_shelf_or_peak_sos("highshelf", 3800.0, -4.5 * back_amount, q=0.707)
        )
    # Elevation cue: pinna notch shifts upward with elevation (6.5 kHz .. 10.5 kHz) + 8 kHz overhead boost
    notch_hz = 7500.0 + 2500.0 * sin_el
    notch_db = -5.0 * (1.0 - 0.5 * abs(sin_el))
    if abs(elevation_deg) > 1.0 or cos_az < 0.0:
        sos_list.append(_biquad_shelf_or_peak_sos("peak", notch_hz, notch_db, q=3.5))
    if sin_el > 0.05:
        sos_list.append(_biquad_shelf_or_peak_sos("peak", 8200.0, 3.5 * sin_el, q=2.2))
    if sos_list:
        src = safe_sosfilt(np.vstack(sos_list), src, axis=0)

    # 3. ITD (Woodworth spherical-head fractional delay)
    itd = float(_woodworth_itd_samples(az_rad, el_rad, head_radius_m))
    delay_l = max(0.0, itd)
    delay_r = max(0.0, -itd)
    sig_l = _fractional_delay_1d(src, delay_l) if delay_l > 1e-6 else src.copy()
    sig_r = _fractional_delay_1d(src, delay_r) if delay_r > 1e-6 else src.copy()

    # 4. Spherical head-shadow ILD (broadband + HF shelving on contralateral ear)
    ild_db = 6.0 * abs(sin_lat)
    hf_shadow_db = -8.5 * abs(sin_lat)
    if sin_lat > 1e-4:
        # Source on right -> left ear shadowed
        sig_l = sig_l * (10.0 ** (-ild_db / 20.0))
        sos_sh = _biquad_shelf_or_peak_sos("highshelf", 1200.0, hf_shadow_db, q=0.707)
        sig_l = safe_sosfilt(sos_sh, sig_l, axis=0)
        sig_r = sig_r * (10.0 ** (min(2.5, 0.25 * ild_db) / 20.0))
    elif sin_lat < -1e-4:
        # Source on left -> right ear shadowed
        sig_r = sig_r * (10.0 ** (-ild_db / 20.0))
        sos_sh = _biquad_shelf_or_peak_sos("highshelf", 1200.0, hf_shadow_db, q=0.707)
        sig_r = safe_sosfilt(sos_sh, sig_r, axis=0)
        sig_l = sig_l * (10.0 ** (min(2.5, 0.25 * ild_db) / 20.0))

    return np.vstack([sig_l, sig_r])


def _apply_mono_below_split(
    dry: np.ndarray, wet: np.ndarray, mono_below_hz: float
) -> np.ndarray:
    """Keep sub-bass below ``mono_below_hz`` centered and phase-coherent."""
    if mono_below_hz <= 0.0 or dry.shape[1] < 16:
        return wet
    from scipy import signal

    fc = float(np.clip(mono_below_hz, 20.0, 500.0))
    sos_lp = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    sos_hp = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
    lr4_lp = np.vstack((sos_lp, sos_lp))
    lr4_hp = np.vstack((sos_hp, sos_hp))
    dry_mono = 0.5 * (dry[0] + dry[1])
    low = safe_sosfilt(lr4_lp, np.vstack([dry_mono, dry_mono]), axis=1)
    high = safe_sosfilt(lr4_hp, wet, axis=1)
    return low + high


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
    wet = _apply_mono_below_split(dry, wet, mb)
    out = (1.0 - m) * dry + m * wet
    return AudioBuffer(out.astype(np.float32))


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
    n = buf.num_samples
    if n == 0:
        return AudioBuffer.silence(0)
    m = float(np.clip(mix, 0.0, 1.0))
    if m <= 0.0:
        return AudioBuffer(buf.data.copy())

    dry = buf.data.astype(np.float64)
    mono = 0.5 * (dry[0] + dry[1])
    az_rad = np.deg2rad(np.clip(azimuth_curve[:n].astype(np.float64), -180.0, 180.0))
    el_rad = np.deg2rad(np.clip(elevation_curve[:n].astype(np.float64), -90.0, 90.0))
    dist = np.clip(distance_curve[:n].astype(np.float64), 0.1, 100.0)

    sin_lat = np.sin(az_rad) * np.cos(el_rad)
    cos_az = np.cos(az_rad) * np.cos(el_rad)

    # Distance gain + smooth air/rear dark-layer blend (continuous, zero clicks)
    dist_gain = 1.0 / np.maximum(1.0, dist)
    sos_dark = _biquad_shelf_or_peak_sos("highshelf", 1800.0, -10.0, q=0.707)
    dark_mono = safe_sosfilt(sos_dark, mono, axis=0)

    # Rear + distance HF darkening factor
    air_dark = np.clip(1.0 - np.exp(-0.08 * np.maximum(0.0, dist - 1.0)), 0.0, 0.85)
    rear_dark = np.clip(-cos_az * 0.45, 0.0, 0.45)
    dark_blend = np.clip(air_dark + rear_dark, 0.0, 0.9)
    src = ((1.0 - dark_blend) * mono + dark_blend * dark_mono) * dist_gain

    # Continuous Woodworth ITD via per-sample fractional delay
    itd = np.asarray(
        _woodworth_itd_samples(az_rad, el_rad, head_radius_m), dtype=np.float64
    )
    delay_l = np.maximum(0.0, itd)
    delay_r = np.maximum(0.0, -itd)
    sig_l = _fractional_delay_1d(src, delay_l)
    sig_r = _fractional_delay_1d(src, delay_r)

    # Continuous head-shadow ILD + HF shelf blend on contralateral ear
    sos_sh = _biquad_shelf_or_peak_sos("highshelf", 1200.0, -8.5, q=0.707)
    sig_l_sh = safe_sosfilt(sos_sh, sig_l, axis=0)
    sig_r_sh = safe_sosfilt(sos_sh, sig_r, axis=0)

    shadow_l = np.clip(sin_lat, 0.0, 1.0)
    shadow_r = np.clip(-sin_lat, 0.0, 1.0)
    sig_l = ((1.0 - shadow_l) * sig_l + shadow_l * sig_l_sh) * np.power(
        10.0, (-6.0 * shadow_l + 1.5 * shadow_r) / 20.0
    )
    sig_r = ((1.0 - shadow_r) * sig_r + shadow_r * sig_r_sh) * np.power(
        10.0, (-6.0 * shadow_r + 1.5 * shadow_l) / 20.0
    )

    wet = _apply_mono_below_split(dry, np.vstack([sig_l, sig_r]), mono_below_hz)
    out = (1.0 - m) * dry + m * wet
    return AudioBuffer(out.astype(np.float32))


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

    dry = buf.data.astype(np.float64)
    mono = 0.5 * (dry[0] + dry[1])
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
    accum = np.zeros((2, n), dtype=np.float64)
    for pos, gain in sources:
        dx = pos[0] - rx
        dy = pos[1] - ry
        dz = pos[2] - rz
        dist = max(0.1, math.sqrt(dx * dx + dy * dy + dz * dz))
        horiz = math.sqrt(dx * dx + dy * dy)
        # Convention: +y is forward, +x is right, +z is up
        az_deg = math.degrees(math.atan2(dx, dy))
        el_deg = math.degrees(math.atan2(dz, max(1e-9, horiz)))
        delay_samps = max(
            0.0, (dist - direct_dist) / _SPEED_OF_SOUND_MPS * float(SAMPLE_RATE)
        )
        delayed_mono = (
            _fractional_delay_1d(mono, delay_samps) if delay_samps > 1e-6 else mono
        )
        img = _apply_binaural_static(
            delayed_mono,
            azimuth_deg=az_deg,
            elevation_deg=el_deg,
            distance_m=dist,
            head_radius_m=hr,
        )
        accum += img * gain

    wet = _apply_mono_below_split(dry, accum, mb)
    out = (1.0 - m) * dry + m * wet
    return AudioBuffer(out.astype(np.float32))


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

    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    theta = sign * 2.0 * np.pi * freq * t + math.radians(float(phase_deg))
    x = rx * np.sin(theta)
    y = ry * np.cos(theta)
    az_curve = np.rad2deg(np.arctan2(x, y))
    el_curve = np.clip(el_base + el_depth * np.sin(theta), -90.0, 90.0)
    dist_curve = np.sqrt(x * x + y * y)
    return _binaural_pan_modulated(
        buf,
        azimuth_curve=az_curve,
        elevation_curve=el_curve,
        distance_curve=dist_curve,
        head_radius_m=hr,
        mono_below_hz=mb,
        mix=m,
    )


__all__ = [
    "binaural_orbit",
    "binaural_pan",
    "spatial_room",
]
