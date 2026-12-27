"""First-Order Ambisonics (AmbiX/FuMa), measured SOFA/KEMAR HRTF binaural, and 5.1/7.1 surround DSP."""

from __future__ import annotations

import json
import math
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
) -> MultichannelBuffer:
    """Apply 4-channel B-format FFT convolution to an FOA buffer."""
    buf = validate_multichannel_buffer(buf, parameter="buf")
    ir = validate_multichannel_buffer(ir, parameter="ir")
    m = validate_finite_float("mix", mix)
    if not (0.0 <= m <= 1.0):
        raise ParameterValidationError(
            f"mix must be in [0.0, 1.0], got {m}", parameter="mix", value=m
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
    for ch in range(4):
        wet[ch] = signal.fftconvolve(
            src.data[ch].astype(np.float64),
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

    # Decode FOA to 6 octahedral virtual speakers (mode-matching weights)
    w_sig = src.data[0].astype(np.float64)
    y_sig = src.data[1].astype(np.float64)
    z_sig = src.data[2].astype(np.float64)
    x_sig = src.data[3].astype(np.float64)

    n_spk = len(_OCTAHEDRAL_SPEAKERS)
    spk_scale = 1.0 / float(n_spk)
    spk_signals: list[np.ndarray] = []
    for az_deg, el_deg in _OCTAHEDRAL_SPEAKERS:
        az = -math.radians(az_deg)
        el = math.radians(el_deg)
        cos_el = math.cos(el)
        # Max-rE weighting (0.577 on first-order terms) for smooth spatial localization
        re = 0.577350269
        sig = spk_scale * (
            w_sig
            + re
            * (
                math.sin(az) * cos_el * y_sig
                + math.sin(el) * z_sig
                + math.cos(az) * cos_el * x_sig
            )
        )
        spk_signals.append(sig)

    if sofa_path is not None:
        from scipy import signal

        positions, hrirs = _load_sofa_hrir_table(sofa_path)
        acc = np.zeros((2, n), dtype=np.float64)
        for (az_deg, el_deg), sig in zip(
            _OCTAHEDRAL_SPEAKERS, spk_signals, strict=True
        ):
            # SOFA azimuth convention is CCW (+left)
            hrir = _nearest_hrir(positions, hrirs, -az_deg, el_deg)
            for ear in range(2):
                conv = signal.fftconvolve(sig, hrir[ear], mode="full")[:n]
                acc[ear] += conv
        return AudioBuffer(acc.astype(np.float32))

    # Deterministic Woodworth ITD/ILD binaural fallback reusing vibewhl.fx.spatial
    from vibewhl.fx.spatial import _apply_binaural_static

    acc = np.zeros((2, n), dtype=np.float64)
    for (az_deg, el_deg), sig in zip(_OCTAHEDRAL_SPEAKERS, spk_signals, strict=True):
        rendered = _apply_binaural_static(
            sig,
            azimuth_deg=float(az_deg),
            elevation_deg=float(el_deg),
            distance_m=1.5,
            head_radius_m=0.0875,
        )
        acc += rendered
    return AudioBuffer(acc.astype(np.float32))


def decode_foa_surround(
    buf: MultichannelBuffer,
    *,
    layout: ChannelLayout | str = ChannelLayout.SURROUND_5_1,
    lfe_cutoff_hz: float = 80.0,
    lfe_gain_db: float = 0.0,
) -> MultichannelBuffer:
    """Decode FOA AmbiX/FuMa to 5.1 or 7.1 surround with causal LR4 LFE bass management."""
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

    n_main = sum(1 for a in speaker_az if a is not None)
    norm = 1.0 / math.sqrt(float(n_main))
    re = 0.70710678  # 2D max-rE weight

    # Causal LR4 LFE lowpass on omnidirectional W channel
    sos_lp2 = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
    sos_lr4_lp = np.vstack((sos_lp2, sos_lp2))
    lfe_sig = safe_sosfilt(sos_lr4_lp, w_sig) * (10.0 ** (lfe_db / 20.0))

    out = np.empty((len(speaker_az), n), dtype=np.float32)
    for ch_idx, az_deg in enumerate(speaker_az):
        if az_deg is None:
            out[ch_idx] = lfe_sig.astype(np.float32)
        else:
            az_ccw = -math.radians(az_deg)
            ch_sig = norm * (
                w_sig + re * (math.cos(az_ccw) * x_sig + math.sin(az_ccw) * y_sig)
            )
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
