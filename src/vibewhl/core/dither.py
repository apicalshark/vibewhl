"""Pure-Python deterministic TPDF dithering and error-feedback noise shaping."""

from __future__ import annotations

from typing import Literal

import numpy as np

DitherMode = Literal["none", "tpdf", "noise_shaped"]

_VALID_DITHER_MODES: frozenset[str] = frozenset({"none", "tpdf", "noise_shaped"})

_SUBTYPE_BIT_DEPTHS: dict[str, int] = {
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
}

_FLOAT_SUBTYPES: frozenset[str] = frozenset({"FLOAT", "DOUBLE"})


def normalize_dither_mode(mode: str | None) -> DitherMode:
    """Validate and normalize a dither mode string."""
    if mode is None:
        return "none"
    key = str(mode).strip().lower()
    if key not in _VALID_DITHER_MODES:
        valid = ", ".join(sorted(_VALID_DITHER_MODES))
        raise ValueError(f"Unknown dither mode '{mode}'. Valid modes: {valid}")
    return key  # type: ignore[return-value]


def subtype_bit_depth(subtype: str) -> int | None:
    """Return integer PCM bit depth for ``subtype``, or ``None`` for float/non-PCM subtypes."""
    key = str(subtype).strip().upper()
    if key in _FLOAT_SUBTYPES:
        return None
    return _SUBTYPE_BIT_DEPTHS.get(key)


def _noise_shape_channel(
    scaled_x: np.ndarray,
    tpdf_lsb: np.ndarray,
    lo_int: float,
    hi_int: float,
) -> np.ndarray:
    """Apply 2nd-order high-pass error-feedback noise shaping in LSB units.

    Uses NTF(z) = (1 - z^-1)(1 - 0.5 z^-1) = 1 - 1.5 z^-1 + 0.5 z^-2, which
    places a double zero at DC/low-mid frequencies and pushes quantization noise
    toward Nyquist while remaining unconditionally stable.
    """
    n = int(scaled_x.shape[0])
    out = np.empty(n, dtype=np.float64)
    e1 = 0.0
    e2 = 0.0
    x_list = scaled_x.tolist()
    d_list = tpdf_lsb.tolist()
    out_list = [0.0] * n
    for i in range(n):
        v = x_list[i] - (1.5 * e1 - 0.5 * e2)
        q = round(v + d_list[i])
        if q < lo_int:
            q = lo_int
        elif q > hi_int:
            q = hi_int
        out_list[i] = q
        err = q - v
        if err > 2.0:
            err = 2.0
        elif err < -2.0:
            err = -2.0
        e2 = e1
        e1 = err
    out[:] = out_list
    return out


def apply_dither(
    data: np.ndarray,
    *,
    bit_depth: int = 16,
    mode: DitherMode = "tpdf",
    seed: int = 0,
    sample_axis: int = -1,
) -> np.ndarray:
    """Apply deterministic TPDF dither or 2nd-order noise shaping to ``data``.

    Returns a ``float64`` array quantized to the exact ``bit_depth`` signed PCM
    grid so downstream integer encoders (e.g. ``soundfile.write``) reproduce
    the dithered integer samples without double-quantization.
    """
    norm_mode = normalize_dither_mode(mode)
    if bit_depth < 2 or bit_depth > 32:
        raise ValueError(f"bit_depth must be between 2 and 32, got {bit_depth}")

    arr = np.asarray(data, dtype=np.float64)
    if norm_mode == "none" or arr.size == 0:
        return arr.copy()

    scale = float(1 << (bit_depth - 1))
    lo_int = -scale
    hi_int = scale - 1.0
    rng = np.random.default_rng(seed)

    # Move sample axis to the last dimension for uniform channel iteration.
    work = np.moveaxis(arr, sample_axis, -1)
    orig_shape = work.shape
    flat = work.reshape(-1, orig_shape[-1])
    scaled = flat * scale

    # TPDF noise in [-1.0, +1.0] LSB (sum of two independent U(-0.5, 0.5)).
    tpdf_lsb = rng.uniform(-0.5, 0.5, size=scaled.shape) + rng.uniform(
        -0.5, 0.5, size=scaled.shape
    )

    if norm_mode == "tpdf":
        quantized = np.clip(np.rint(scaled + tpdf_lsb), lo_int, hi_int)
    else:
        quantized = np.empty_like(scaled)
        for ch in range(scaled.shape[0]):
            quantized[ch] = _noise_shape_channel(scaled[ch], tpdf_lsb[ch], lo_int, hi_int)

    result = (quantized / scale).reshape(orig_shape)
    return np.ascontiguousarray(np.moveaxis(result, -1, sample_axis), dtype=np.float64)


def dither_for_subtype(
    frames_ch: np.ndarray,
    *,
    subtype: str = "PCM_24",
    mode: DitherMode = "none",
    seed: int = 0,
) -> np.ndarray:
    """Apply dither to ``(N, C)`` frames for integer PCM subtypes; skip float subtypes."""
    norm_mode = normalize_dither_mode(mode)
    bits = subtype_bit_depth(subtype)
    if norm_mode == "none" or bits is None:
        return frames_ch
    return apply_dither(
        frames_ch,
        bit_depth=bits,
        mode=norm_mode,
        seed=seed,
        sample_axis=0,
    )
