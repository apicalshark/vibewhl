"""First-Order Ambisonics (AmbiX/FuMa), measured SOFA/KEMAR HRTF binaural, and 5.1/7.1 surround DSP."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from vibewhl.core._denormal import safe_sosfilt
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import ParameterValidationError, validate_finite_float
from vibewhl.core.multichannel import (
    ChannelLayout,
    MultichannelBuffer,
    resolve_channel_layout,
    validate_multichannel_buffer,
)

_SQRT2 = math.sqrt(2.0)
_INV_SQRT2 = 1.0 / _SQRT2

# 6-point octahedral virtual speaker array for FOA binaural decode:
# (azimuth_deg [+right], elevation_deg [+up])
_OCTAHEDRAL_SPEAKERS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),  # Front (+X)
    (180.0, 0.0),  # Back (-X)
    (-90.0, 0.0),  # Left (+Y)
    (90.0, 0.0),  # Right (-Y)
    (0.0, 90.0),  # Top (+Z)
    (0.0, -90.0),  # Bottom (-Z)
)


def encode_foa_ambix(
    buf: AudioBuffer,
    *,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    distance_m: float = 1.0,
) -> MultichannelBuffer:
    """Encode a stereo ``AudioBuffer`` into FOA AmbiX (ACN ``W, Y, Z, X`` / SN3D).

    Convention: ``azimuth_deg`` is clockwise-positive (``+90°`` = right, ``-90°`` = left,
    ``0°`` = front), matching ``binaural_pan`` and surround speaker layouts.
    """
    buf = validate_audio_buffer(buf, parameter="buf")
    az_deg = validate_finite_float("azimuth_deg", azimuth_deg)
    el_deg = validate_finite_float("elevation_deg", elevation_deg)
    dist = validate_finite_float("distance_m", distance_m)
    if dist < 0.1:
        raise ParameterValidationError(
            f"distance_m must be >= 0.1, got {dist}",
            parameter="distance_m",
            value=dist,
        )
    if buf.num_samples == 0:
        return MultichannelBuffer.silence(ChannelLayout.FOA_AMBIX, 0)

    mono = 0.5 * (buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64))
    # Inverse distance rolloff anchored at 1.0 m
    atten = 1.0 / max(1.0, dist)
    # Ambisonics math uses counter-clockwise azimuth (+left = +Y)
    az = -math.radians(az_deg)
    el = math.radians(max(-90.0, min(90.0, el_deg)))
    cos_el = math.cos(el)

    g_w = 1.0 * atten
    g_y = math.sin(az) * cos_el * atten
    g_z = math.sin(el) * atten
    g_x = math.cos(az) * cos_el * atten

    out = np.empty((4, buf.num_samples), dtype=np.float32)
    out[0] = (mono * g_w).astype(np.float32)
    out[1] = (mono * g_y).astype(np.float32)
    out[2] = (mono * g_z).astype(np.float32)
    out[3] = (mono * g_x).astype(np.float32)
    return MultichannelBuffer(out, layout=ChannelLayout.FOA_AMBIX)


def fuma_to_ambix(buf: MultichannelBuffer) -> MultichannelBuffer:
    """Convert FOA FuMa ``(W, X, Y, Z)`` to FOA AmbiX ``(W, Y, Z, X)`` (SN3D/ACN)."""
    buf = validate_multichannel_buffer(buf, parameter="buf")
    if buf.layout == ChannelLayout.FOA_AMBIX:
        return MultichannelBuffer(buf.data.copy(), layout=ChannelLayout.FOA_AMBIX)
    if buf.layout != ChannelLayout.FOA_FUMA:
        raise ParameterValidationError(
            f"fuma_to_ambix requires FOA_FUMA (or FOA_AMBIX), got {buf.layout.value}",
            parameter="layout",
            value=buf.layout.value,
        )
    out = np.empty_like(buf.data)
    out[0] = (buf.data[0] * np.float32(_SQRT2)).astype(np.float32)  # W
    out[1] = buf.data[2]  # Y
    out[2] = buf.data[3]  # Z
    out[3] = buf.data[1]  # X
    return MultichannelBuffer(out, layout=ChannelLayout.FOA_AMBIX)


def rotate_foa_ambix(
    buf: MultichannelBuffer,
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> MultichannelBuffer:
    """Rotate an FOA AmbiX soundfield by 3-axis yaw/pitch/roll (degrees).

    Preserves W (omnidirectional) and total dipole energy ``X^2 + Y^2 + Z^2``.
    """
    buf = validate_multichannel_buffer(buf, parameter="buf")
    if buf.layout == ChannelLayout.FOA_FUMA:
        buf = fuma_to_ambix(buf)
    elif buf.layout != ChannelLayout.FOA_AMBIX:
        raise ParameterValidationError(
            f"rotate_foa_ambix requires FOA_AMBIX, got {buf.layout.value}",
            parameter="layout",
            value=buf.layout.value,
        )
    yaw = math.radians(validate_finite_float("yaw_deg", yaw_deg))
    pitch = math.radians(validate_finite_float("pitch_deg", pitch_deg))
    roll = math.radians(validate_finite_float("roll_deg", roll_deg))
    if abs(yaw) < 1e-12 and abs(pitch) < 1e-12 and abs(roll) < 1e-12:
        return MultichannelBuffer(buf.data.copy(), layout=ChannelLayout.FOA_AMBIX)

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    # Standard right-handed 3D rotation matrices on (X, Y, Z)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    rot = rz @ ry @ rx

    # Extract (X, Y, Z) from AmbiX (W=0, Y=1, Z=2, X=3)
    xyz = np.vstack(
        [
            buf.data[3].astype(np.float64),
            buf.data[1].astype(np.float64),
            buf.data[2].astype(np.float64),
        ]
    )
    rot_xyz = rot @ xyz
    out = np.empty_like(buf.data)
    out[0] = buf.data[0]
    out[1] = rot_xyz[1].astype(np.float32)  # Y
    out[2] = rot_xyz[2].astype(np.float32)  # Z
    out[3] = rot_xyz[0].astype(np.float32)  # X
    return MultichannelBuffer(out, layout=ChannelLayout.FOA_AMBIX)


def convolve_foa_bformat(
    buf: MultichannelBuffer,
    ir: MultichannelBuffer,
    *,
    mix: float = 1.0,
    mode: str = "bformat_rir",
) -> MultichannelBuffer:
    """Apply 4-channel B-format FFT convolution to an FOA buffer.

    - ``mode="bformat_rir"`` (default): excites all 4 B-format RIR channels
      ``(W, Y, Z, X)`` from the omnidirectional pressure channel ``W`` of ``buf``,
      producing physically accurate directional room reflections for a B-format RIR.
    - ``mode="diagonal"``: legacy channel-by-channel diagonal convolution
      (``buf[ch] * ir[ch]``).
    """
    buf = validate_multichannel_buffer(buf, parameter="buf")
    ir = validate_multichannel_buffer(ir, parameter="ir")
    m = validate_finite_float("mix", mix)
    if not (0.0 <= m <= 1.0):
        raise ParameterValidationError(
            f"mix must be in [0.0, 1.0], got {m}", parameter="mix", value=m
        )
    conv_mode = str(mode).strip().lower()
    if conv_mode not in ("bformat_rir", "diagonal"):
        raise ParameterValidationError(
            f"mode must be 'bformat_rir' or 'diagonal', got {mode!r}",
            parameter="mode",
            value=mode,
        )
    src = fuma_to_ambix(buf) if buf.layout == ChannelLayout.FOA_FUMA else buf
    ir_ambix = fuma_to_ambix(ir) if ir.layout == ChannelLayout.FOA_FUMA else ir
    if (
        src.layout != ChannelLayout.FOA_AMBIX
        or ir_ambix.layout != ChannelLayout.FOA_AMBIX
    ):
        raise ParameterValidationError(
            "convolve_foa_bformat requires FOA_AMBIX or FOA_FUMA buffers",
            parameter="layout",
            value=(src.layout.value, ir_ambix.layout.value),
        )
    if src.num_samples == 0 or ir_ambix.num_samples == 0 or m <= 0.0:
        return MultichannelBuffer(src.data.copy(), layout=ChannelLayout.FOA_AMBIX)

    from scipy import signal

    n_out = src.num_samples + ir_ambix.num_samples - 1
    wet = np.empty((4, n_out), dtype=np.float32)
    w_src = src.data[0].astype(np.float64)
    for ch in range(4):
        in_ch = w_src if conv_mode == "bformat_rir" else src.data[ch].astype(np.float64)
        wet[ch] = signal.fftconvolve(
            in_ch,
            ir_ambix.data[ch].astype(np.float64),
            mode="full",
        ).astype(np.float32)

    if m >= 1.0 - 1e-6:
        return MultichannelBuffer(wet, layout=ChannelLayout.FOA_AMBIX)
    dry_pad = np.zeros((4, n_out), dtype=np.float32)
    dry_pad[:, : src.num_samples] = src.data
    blended = (dry_pad * (1.0 - m) + wet * m).astype(np.float32)
    return MultichannelBuffer(blended, layout=ChannelLayout.FOA_AMBIX)


def _load_sofa_hrir_table(
    sofa_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(positions_deg (M, 2), hrirs (M, 2, L))`` from a SOFA (NetCDF/HDF5), NPZ, or JSON file."""
    path = Path(sofa_path)
    if not path.exists():
        raise ParameterValidationError(
            f"HRTF/SOFA file not found: {path}",
            parameter="sofa_path",
            value=str(path),
        )
    suffix = path.suffix.lower()
    if suffix == ".npz":
        npz = np.load(str(path))
        positions = np.asarray(npz["positions"], dtype=np.float64)
        hrirs = np.asarray(npz["hrirs"], dtype=np.float64)
        return positions[:, :2], hrirs
    if suffix == ".json":
        obj: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        positions = np.asarray(obj["positions"], dtype=np.float64)
        hrirs = np.asarray(obj["hrirs"], dtype=np.float64)
        return positions[:, :2], hrirs

    # Try HDF5 (h5py) or NetCDF3 (scipy.io.netcdf_file) for standard .sofa files
    try:
        import h5py  # type: ignore[import-not-found]

        with h5py.File(str(path), "r") as f:
            positions = np.asarray(f["SourcePosition"][:], dtype=np.float64)[:, :2]
            hrirs = np.asarray(f["Data.IR"][:], dtype=np.float64)
            return positions, hrirs
    except (ImportError, OSError, KeyError, ValueError, RuntimeError):
        pass

    from scipy.io import netcdf_file

    try:
        with netcdf_file(str(path), "r", mmap=False) as nc:
            positions = np.asarray(
                nc.variables["SourcePosition"].data, dtype=np.float64
            )[:, :2]
            hrirs = np.asarray(nc.variables["Data.IR"].data, dtype=np.float64)
            return positions, hrirs
    except Exception as exc:
        raise ParameterValidationError(
            f"Unable to parse SOFA/HRTF file {path}: {exc}",
            parameter="sofa_path",
            value=str(path),
        ) from exc


def _nearest_hrir(
    positions_deg: np.ndarray, hrirs: np.ndarray, az_deg: float, el_deg: float
) -> np.ndarray:
    """Return ``(2, L)`` HRIR closest on the unit sphere to ``(az_deg, el_deg)``."""
    az_r = math.radians(az_deg)
    el_r = math.radians(el_deg)
    tx = math.cos(el_r) * math.cos(az_r)
    ty = math.cos(el_r) * math.sin(az_r)
    tz = math.sin(el_r)

    p_az = np.radians(positions_deg[:, 0])
    p_el = np.radians(positions_deg[:, 1])
    px = np.cos(p_el) * np.cos(p_az)
    py = np.cos(p_el) * np.sin(p_az)
    pz = np.sin(p_el)
    dots = px * tx + py * ty + pz * tz
    idx = int(np.argmax(dots))
    return np.asarray(hrirs[idx], dtype=np.float64)


_WOODWORTH_IR_LEN = 512


@lru_cache(maxsize=1)
def _octahedral_foa_decode_matrix() -> np.ndarray:
    """Return static ``(6, 4)`` float64 FOA AmbiX (W, Y, Z, X) -> 6-speaker decode matrix.

    Preserves exact 3D SN3D dipole factor ``3`` multiplied by 3D max-rE weight ``1/sqrt(3)``.
    """
    n_spk = len(_OCTAHEDRAL_SPEAKERS)
    spk_scale = 1.0 / float(n_spk)
    re_3d = 1.0 / math.sqrt(3.0)
    dipole_gain = 3.0 * re_3d
    mat = np.empty((n_spk, 4), dtype=np.float64)
    for s_idx, (az_deg, el_deg) in enumerate(_OCTAHEDRAL_SPEAKERS):
        az = -math.radians(az_deg)
        el = math.radians(el_deg)
        cos_el = math.cos(el)
        mat[s_idx, 0] = spk_scale
        mat[s_idx, 1] = spk_scale * dipole_gain * math.sin(az) * cos_el
        mat[s_idx, 2] = spk_scale * dipole_gain * math.sin(el)
        mat[s_idx, 3] = spk_scale * dipole_gain * math.cos(az) * cos_el
    mat.setflags(write=False)
    return mat


@lru_cache(maxsize=16)
def _cached_foa_binaural_filter_bank(
    cache_key: tuple[str, int, int] | None,
) -> np.ndarray:
    """Build and cache precombined ``(4, 2, L)`` float32 FOA-to-binaural filter bank."""
    decode_mat = _octahedral_foa_decode_matrix()
    if cache_key is not None:
        sofa_str, _mtime_ns, _size = cache_key
        positions, hrirs = _load_sofa_hrir_table(sofa_str)
        spk_hrirs = np.stack(
            [
                _nearest_hrir(positions, hrirs, -az_deg, el_deg)
                for az_deg, el_deg in _OCTAHEDRAL_SPEAKERS
            ],
            axis=0,
        )  # (6, 2, L)
    else:
        from vibewhl.fx.spatial import _apply_binaural_static

        imp = np.zeros(_WOODWORTH_IR_LEN, dtype=np.float64)
        imp[0] = 1.0
        spk_hrirs = np.stack(
            [
                _apply_binaural_static(
                    imp,
                    azimuth_deg=float(az_deg),
                    elevation_deg=float(el_deg),
                    distance_m=1.0,
                    head_radius_m=0.0875,
                )
                for az_deg, el_deg in _OCTAHEDRAL_SPEAKERS
            ],
            axis=0,
        )  # (6, 2, L)

    bank = np.ascontiguousarray(
        np.einsum("sc,sel->cel", decode_mat, spk_hrirs), dtype=np.float32
    )
    bank.setflags(write=False)
    return bank


def _get_foa_binaural_filter_bank(
    sofa_path: str | Path | None = None,
) -> np.ndarray:
    """Resolve stat-keyed LRU-cached ``(4, 2, L)`` float32 FOA binaural filter bank."""
    if sofa_path is None:
        return _cached_foa_binaural_filter_bank(None)
    path = Path(sofa_path)
    try:
        st = path.stat()
    except OSError as exc:
        raise ParameterValidationError(
            f"HRTF/SOFA file not found: {path}",
            parameter="sofa_path",
            value=str(path),
        ) from exc
    key = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    return _cached_foa_binaural_filter_bank(key)


def decode_foa_binaural(
    buf: MultichannelBuffer,
    *,
    sofa_path: str | Path | None = None,
) -> AudioBuffer:
    """Decode FOA AmbiX/FuMa to binaural stereo via measured SOFA/KEMAR HRTF or Woodworth fallback."""
    buf = validate_multichannel_buffer(buf, parameter="buf")
    src = fuma_to_ambix(buf) if buf.layout == ChannelLayout.FOA_FUMA else buf
    if src.layout != ChannelLayout.FOA_AMBIX:
        raise ParameterValidationError(
            f"decode_foa_binaural requires FOA_AMBIX or FOA_FUMA, got {buf.layout.value}",
            parameter="layout",
            value=buf.layout.value,
        )
    n = src.num_samples
    if n == 0:
        return AudioBuffer.silence(0)

    from scipy import signal

    bank = _get_foa_binaural_filter_bank(sofa_path)
    acc = np.zeros((2, n), dtype=np.float32)
    for ch in range(4):
        sig_ch = src.data[ch]
        if not np.any(sig_ch):
            continue
        for ear in range(2):
            filt = bank[ch, ear]
            if not np.any(filt):
                continue
            conv = signal.oaconvolve(sig_ch, filt, mode="full")[:n]
            acc[ear] += np.asarray(conv, dtype=np.float32)
    return AudioBuffer(acc)


def _compute_2d_allrad_matrix(main_az_deg: list[float]) -> np.ndarray:
    """Compute energy-normalized 2D AllRAD FOA decoding matrix ``(n_main, 3)`` for ``(W, Y, X)``."""
    n_main = len(main_az_deg)
    # Sort real speakers by angle in [0, 360) clockwise (+right)
    angles_mod = np.array([a % 360.0 for a in main_az_deg], dtype=np.float64)
    order = np.argsort(angles_mod)
    sorted_ang = angles_mod[order]

    n_virt = 36
    re_2d = 1.0 / math.sqrt(2.0)  # 2D max-rE weight
    dipole_2d = 2.0 * re_2d  # Exact 2D dipole factor (2) * max-rE
    dec = np.zeros((n_main, 3), dtype=np.float64)

    for v in range(n_virt):
        theta_deg = (360.0 * v) / float(n_virt)
        az_ccw = -math.radians(theta_deg)
        # 2D FOA sampling row on uniform virtual ring
        d_v = np.array(
            [1.0, dipole_2d * math.sin(az_ccw), dipole_2d * math.cos(az_ccw)],
            dtype=np.float64,
        ) / float(n_virt)

        # Find bracketing real speaker pair on circle
        hi_pos = int(np.searchsorted(sorted_ang, theta_deg, side="right")) % n_main
        lo_pos = (hi_pos - 1) % n_main
        a_lo = float(sorted_ang[lo_pos])
        a_hi = float(sorted_ang[hi_pos])
        span = (a_hi - a_lo) % 360.0
        rel = (theta_deg - a_lo) % 360.0
        if span <= 1e-9 or rel <= 1e-9:
            g_lo, g_hi = 1.0, 0.0
        elif rel >= span - 1e-9:
            g_lo, g_hi = 0.0, 1.0
        else:
            # 2D VBAP tangent/sine panning gains
            half_span = math.radians(0.5 * span)
            phi = math.radians(rel - 0.5 * span)
            s_lo = math.sin(half_span - phi)
            s_hi = math.sin(half_span + phi)
            norm_g = math.hypot(s_lo, s_hi)
            if norm_g > 1e-12:
                g_lo = s_lo / norm_g
                g_hi = s_hi / norm_g
            else:
                g_lo = g_hi = _INV_SQRT2
        dec[order[lo_pos]] += g_lo * d_v
        dec[order[hi_pos]] += g_hi * d_v

    # Energy-normalize across a uniform azimuth sweep so total speaker energy ~= 1.0
    energies = []
    for v in range(n_virt):
        az_ccw = -math.radians((360.0 * v) / float(n_virt))
        enc = np.array([1.0, math.sin(az_ccw), math.cos(az_ccw)], dtype=np.float64)
        spk_g = dec @ enc
        energies.append(float(np.dot(spk_g, spk_g)))
    mean_e = float(np.mean(energies)) if energies else 1.0
    if mean_e > 1e-12:
        dec /= math.sqrt(mean_e)
    return dec


def decode_foa_surround(
    buf: MultichannelBuffer,
    *,
    layout: ChannelLayout | str = ChannelLayout.SURROUND_5_1,
    lfe_cutoff_hz: float = 80.0,
    lfe_gain_db: float = 0.0,
    highpass_mains: bool = True,
) -> MultichannelBuffer:
    """Decode FOA AmbiX/FuMa to 5.1 or 7.1 surround via 2D AllRAD with causal LR4 bass management."""
    buf = validate_multichannel_buffer(buf, parameter="buf")
    target_layout = resolve_channel_layout(layout)
    if target_layout not in (ChannelLayout.SURROUND_5_1, ChannelLayout.SURROUND_7_1):
        raise ParameterValidationError(
            f"decode_foa_surround requires SURROUND_5_1 or SURROUND_7_1, got {target_layout.value}",
            parameter="layout",
            value=target_layout.value,
        )
    fc = validate_finite_float("lfe_cutoff_hz", lfe_cutoff_hz)
    lfe_db = validate_finite_float("lfe_gain_db", lfe_gain_db)
    if not (20.0 <= fc <= 250.0):
        raise ParameterValidationError(
            f"lfe_cutoff_hz must be in [20, 250], got {fc}",
            parameter="lfe_cutoff_hz",
            value=fc,
        )
    src = fuma_to_ambix(buf) if buf.layout == ChannelLayout.FOA_FUMA else buf
    if src.layout != ChannelLayout.FOA_AMBIX:
        raise ParameterValidationError(
            f"decode_foa_surround requires FOA_AMBIX or FOA_FUMA, got {buf.layout.value}",
            parameter="layout",
            value=buf.layout.value,
        )
    n = src.num_samples
    if n == 0:
        return MultichannelBuffer.silence(target_layout, 0)

    from scipy import signal

    # ITU-R BS.775 speaker azimuths (+right) excluding LFE
    if target_layout == ChannelLayout.SURROUND_5_1:
        # (L, R, C, LFE, Ls, Rs)
        speaker_az: tuple[float | None, ...] = (-30.0, 30.0, 0.0, None, -110.0, 110.0)
    else:
        # (L, R, C, LFE, Ls, Rs, Lrs, Rrs)
        speaker_az = (-30.0, 30.0, 0.0, None, -90.0, 90.0, -135.0, 135.0)

    w_sig = src.data[0].astype(np.float64)
    y_sig = src.data[1].astype(np.float64)
    x_sig = src.data[3].astype(np.float64)

    main_az = [float(a) for a in speaker_az if a is not None]
    allrad_mat = _compute_2d_allrad_matrix(main_az)

    # Causal LR4 LFE lowpass on omnidirectional W channel + complementary LR4 HP on mains
    sos_lp2 = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    sos_lr4_lp = np.vstack((sos_lp2, sos_lp2))
    lfe_sig = safe_sosfilt(sos_lr4_lp, w_sig) * (10.0 ** (lfe_db / 20.0))

    sos_lr4_hp: np.ndarray | None = None
    if highpass_mains:
        sos_hp2 = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
        sos_lr4_hp = np.vstack((sos_hp2, sos_hp2))

    wyx = np.vstack((w_sig, y_sig, x_sig))
    mains_decoded = allrad_mat @ wyx

    out = np.empty((len(speaker_az), n), dtype=np.float32)
    main_pos = 0
    for ch_idx, az_deg in enumerate(speaker_az):
        if az_deg is None:
            out[ch_idx] = lfe_sig.astype(np.float32)
        else:
            ch_sig = mains_decoded[main_pos]
            main_pos += 1
            if sos_lr4_hp is not None:
                ch_sig = safe_sosfilt(sos_lr4_hp, ch_sig)
            out[ch_idx] = ch_sig.astype(np.float32)
    return MultichannelBuffer(out, layout=target_layout)


def downmix_surround_to_stereo(buf: MultichannelBuffer) -> AudioBuffer:
    """Apply ITU-R BS.775 stereo downmix from 5.1 or 7.1 surround to canonical stereo ``AudioBuffer``."""
    buf = validate_multichannel_buffer(buf, parameter="buf")
    if buf.layout not in (ChannelLayout.SURROUND_5_1, ChannelLayout.SURROUND_7_1):
        raise ParameterValidationError(
            f"downmix_surround_to_stereo requires SURROUND_5_1 or SURROUND_7_1, "
            f"got {buf.layout.value}",
            parameter="layout",
            value=buf.layout.value,
        )
    if buf.num_samples == 0:
        return AudioBuffer.silence(0)

    d = buf.data.astype(np.float64, copy=False)
    # Channel order: 0=L, 1=R, 2=C, 3=LFE, 4=Ls, 5=Rs [, 6=Lrs, 7=Rrs]
    lo = d[0] + _INV_SQRT2 * d[2] + _INV_SQRT2 * d[4]
    ro = d[1] + _INV_SQRT2 * d[2] + _INV_SQRT2 * d[5]
    if buf.layout == ChannelLayout.SURROUND_7_1:
        lo = lo + _INV_SQRT2 * d[6]
        ro = ro + _INV_SQRT2 * d[7]
    return AudioBuffer(np.vstack([lo, ro]).astype(np.float32))


__all__ = [
    "convolve_foa_bformat",
    "decode_foa_binaural",
    "decode_foa_surround",
    "downmix_surround_to_stereo",
    "encode_foa_ambix",
    "fuma_to_ambix",
    "rotate_foa_ambix",
]
