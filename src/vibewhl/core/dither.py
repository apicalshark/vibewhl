"""Deterministic TPDF dithering and Numba-accelerated error-feedback noise shaping."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Literal

import numpy as np

from vibewhl.core.errors import (
    ParameterValidationError,
    TypeValidationError,
)
from vibewhl.core.params import Param

DitherMode = Literal["none", "auto", "tpdf", "noise_shaped"]
ResolvedDitherMode = Literal["none", "tpdf", "noise_shaped"]

_VALID_DITHER_MODES: frozenset[str] = frozenset(
    {"none", "auto", "tpdf", "noise_shaped"}
)

_SUBTYPE_BIT_DEPTHS: dict[str, int] = {
    "PCM_S8": 8,
    "PCM_U8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
}

_FLOAT_SUBTYPES: frozenset[str] = frozenset({"FLOAT", "DOUBLE"})

_DITHER_BLOCK_FRAMES = 65536

_NOISE_SHAPE_STATEFUL_IMPL: (
    Callable[
        [np.ndarray, np.ndarray, float, float, float, float],
        tuple[np.ndarray, float, float],
    ]
    | None
) = None


def normalize_dither_mode(mode: DitherMode | bool | str | None) -> DitherMode:
    """Validate and normalize a dither mode string or legacy boolean flag."""
    if mode is None:
        return "none"
    if isinstance(mode, bool):
        return "auto" if mode else "none"
    if not isinstance(mode, str):
        raise TypeValidationError(
            f"dither must be a str, bool, or None; got {type(mode).__name__}",
            parameter="mode",
            expected_type="str | bool | None",
            actual_type=type(mode).__name__,
            hint="Pass one of 'none', 'auto', 'tpdf', or 'noise_shaped' (or a bool/None).",
        )
    key = mode.strip().lower()
    if key not in _VALID_DITHER_MODES:
        valid = ", ".join(sorted(_VALID_DITHER_MODES))
        raise ParameterValidationError(
            f"Unknown dither mode '{mode}'. Valid modes: {valid}",
            parameter="mode",
            value=mode,
            hint=f"Choose one of: {valid}.",
        )
    return key  # type: ignore[return-value]


def subtype_bit_depth(subtype: str) -> int | None:
    """Return integer PCM bit depth for ``subtype``, or ``None`` for float/non-PCM subtypes."""
    key = str(subtype).strip().upper()
    if key in _FLOAT_SUBTYPES:
        return None
    return _SUBTYPE_BIT_DEPTHS.get(key)


def resolve_dither_mode(mode: str | None, subtype: str) -> ResolvedDitherMode:
    """Resolve ``"auto"`` to ``"tpdf"`` for ``PCM_16`` and ``"none"`` otherwise."""
    norm = normalize_dither_mode(mode)
    if norm == "auto":
        return "tpdf" if str(subtype).strip().upper() == "PCM_16" else "none"
    return norm


def _get_noise_shape_stateful_impl() -> Callable[
    [np.ndarray, np.ndarray, float, float, float, float],
    tuple[np.ndarray, float, float],
]:
    """Lazily compile the shared stateful Numba noise-shaping kernel (ADR 0005 safe)."""
    global _NOISE_SHAPE_STATEFUL_IMPL
    if _NOISE_SHAPE_STATEFUL_IMPL is not None:
        return _NOISE_SHAPE_STATEFUL_IMPL
    try:
        from numba import njit

        @njit(cache=True)
        def _noise_shape_stateful_njit(
            scaled_x: np.ndarray,
            tpdf_lsb: np.ndarray,
            lo_int: float,
            hi_int: float,
            e1_init: float,
            e2_init: float,
        ) -> tuple[np.ndarray, float, float]:
            n = scaled_x.shape[0]
            out = np.empty(n, dtype=np.float64)
            e1 = e1_init
            e2 = e2_init
            for i in range(n):
                v = scaled_x[i] - (1.5 * e1 - 0.5 * e2)
                q = np.rint(v + tpdf_lsb[i])
                if q < lo_int:
                    q = lo_int
                elif q > hi_int:
                    q = hi_int
                out[i] = q
                err = q - v
                if err > 2.0:
                    err = 2.0
                elif err < -2.0:
                    err = -2.0
                e2 = e1
                e1 = err
            return out, e1, e2

        _NOISE_SHAPE_STATEFUL_IMPL = _noise_shape_stateful_njit
    except (
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ):  # pragma: no cover - fallback when numba is unavailable
        _NOISE_SHAPE_STATEFUL_IMPL = _noise_shape_channel_stateful_py
    return _NOISE_SHAPE_STATEFUL_IMPL


def _noise_shape_channel_stateful(
    scaled_x: np.ndarray,
    tpdf_lsb: np.ndarray,
    lo_int: float,
    hi_int: float,
    e1_init: float = 0.0,
    e2_init: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    """Apply stateful 2nd-order high-pass error-feedback noise shaping in LSB units."""
    impl = _get_noise_shape_stateful_impl()
    return impl(
        np.ascontiguousarray(scaled_x, dtype=np.float64),
        np.ascontiguousarray(tpdf_lsb, dtype=np.float64),
        float(lo_int),
        float(hi_int),
        float(e1_init),
        float(e2_init),
    )


def apply_dither(
    data: np.ndarray,
    *,
    bit_depth: Annotated[
        int,
        Param(min=8, max=32, unit="bits", description="Target integer PCM bit depth"),
    ] = 16,
    mode: Annotated[
        DitherMode,
        Param(description="Dither algorithm"),
    ] = "tpdf",
    seed: Annotated[
        int | None,
        Param(min=0, description="Deterministic PRNG seed"),
    ] = 0,
    sample_axis: Annotated[
        int,
        Param(min=-2, max=1, description="Array axis representing audio samples"),
    ] = -1,
) -> np.ndarray:
    """Apply deterministic TPDF dither or 2nd-order noise shaping to ``data``.

    Returns a ``float64`` array quantized to the exact ``bit_depth`` signed PCM
    grid ``[-1.0, (2^(bit_depth-1) - 1) / 2^(bit_depth-1)]`` so downstream
    integer encoders (e.g. ``soundfile.write``) reproduce the dithered integer
    samples without double-quantization or positive full-scale wrap.
    """
    norm_mode = normalize_dither_mode(mode)
    if norm_mode == "auto":
        norm_mode = "tpdf" if bit_depth == 16 else "none"
    if isinstance(bit_depth, bool) or not isinstance(bit_depth, int):
        raise TypeValidationError(
            f"bit_depth must be an integer between 2 and 32, got {bit_depth!r}",
            parameter="bit_depth",
            expected_type="int",
            actual_type=type(bit_depth).__name__,
            hint="Pass an integer PCM bit depth such as 16, 24, or 32.",
        )
    if bit_depth < 2 or bit_depth > 32:
        raise ParameterValidationError(
            f"bit_depth must be between 2 and 32, got {bit_depth}",
            parameter="bit_depth",
            value=bit_depth,
            valid_range="2..32",
            hint="Pass an integer PCM bit depth between 2 and 32 (e.g., 16 or 24).",
        )

    arr = np.asarray(data, dtype=np.float64)
    if norm_mode == "none" or arr.size == 0:
        return arr.copy()

    scale = float(1 << (bit_depth - 1))
    inv_scale = 1.0 / scale
    lo_int = -scale
    hi_int = scale - 1.0
    rng = np.random.default_rng(seed)

    # Move sample axis to the last dimension for uniform bounded-block channel iteration.
    work = np.moveaxis(arr, sample_axis, -1)
    orig_shape = work.shape
    n_frames = int(orig_shape[-1])
    flat = work.reshape(-1, n_frames)
    n_ch = flat.shape[0]
    out_flat = np.empty_like(flat, dtype=np.float64)

    e1 = np.zeros(n_ch, dtype=np.float64)
    e2 = np.zeros(n_ch, dtype=np.float64)

    for start in range(0, n_frames, _DITHER_BLOCK_FRAMES):
        end = min(n_frames, start + _DITHER_BLOCK_FRAMES)
        blk_len = end - start
        scaled_blk = flat[:, start:end] * scale
        tpdf_blk = rng.uniform(-0.5, 0.5, size=(n_ch, blk_len)) + rng.uniform(
            -0.5, 0.5, size=(n_ch, blk_len)
        )
        if norm_mode == "tpdf":
            q_blk = np.clip(np.rint(scaled_blk + tpdf_blk), lo_int, hi_int)
            out_flat[:, start:end] = q_blk * inv_scale
        else:
            for ch in range(n_ch):
                q_ch, e1_new, e2_new = _noise_shape_channel_stateful(
                    scaled_blk[ch],
                    tpdf_blk[ch],
                    lo_int,
                    hi_int,
                    float(e1[ch]),
                    float(e2[ch]),
                )
                out_flat[ch, start:end] = q_ch * inv_scale
                e1[ch] = e1_new
                e2[ch] = e2_new

    result = out_flat.reshape(orig_shape)
    return np.ascontiguousarray(np.moveaxis(result, -1, sample_axis), dtype=np.float64)


def dither_for_subtype(
    frames_ch: np.ndarray,
    *,
    subtype: Annotated[
        str,
        Param(
            choices=(
                "PCM_S8",
                "PCM_U8",
                "PCM_16",
                "PCM_24",
                "PCM_32",
                "FLOAT",
                "DOUBLE",
            ),
            description="SoundFile PCM or float subtype",
        ),
    ] = "PCM_24",
    mode: Annotated[
        DitherMode,
        Param(description="Dither algorithm"),
    ] = "none",
    seed: Annotated[
        int | None,
        Param(min=0, description="Deterministic PRNG seed"),
    ] = 0,
) -> np.ndarray:
    """Apply dither to ``(N, C)`` frames for integer PCM subtypes; skip float subtypes."""
    resolved = resolve_dither_mode(mode, subtype)
    bits = subtype_bit_depth(subtype)
    if resolved == "none" or bits is None:
        return frames_ch
    return apply_dither(
        frames_ch,
        bit_depth=bits,
        mode=resolved,
        seed=seed,
        sample_axis=0,
    )


def _noise_shape_channel_stateful_py(
    scaled_x: np.ndarray,
    tpdf_lsb: np.ndarray,
    lo_int: float,
    hi_int: float,
    e1_init: float,
    e2_init: float,
) -> tuple[np.ndarray, float, float]:
    """Stateful 2nd-order high-pass error-feedback noise shaping across chunks."""
    n = int(scaled_x.shape[0])
    out = np.empty(n, dtype=np.float64)
    e1 = float(e1_init)
    e2 = float(e2_init)
    x_list = scaled_x.tolist()
    d_list = tpdf_lsb.tolist()
    out_list = [0.0] * n
    for i in range(n):
        v = x_list[i] - (1.5 * e1 - 0.5 * e2)
        q = float(round(v + d_list[i]))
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
    return out, e1, e2


class StreamingDitherer:
    """Stateful chunk-by-chunk ditherer preserving RNG and 2nd-order error-feedback state."""

    def __init__(
        self,
        *,
        subtype: str = "PCM_24",
        mode: DitherMode | bool | str | None = "auto",
        seed: int | None = 0,
        num_channels: int = 2,
    ) -> None:
        self.subtype = str(subtype).strip().upper()
        self.mode: ResolvedDitherMode = resolve_dither_mode(
            normalize_dither_mode(mode), self.subtype
        )
        self.bit_depth: int | None = subtype_bit_depth(self.subtype)
        self.num_channels = int(num_channels)
        self._rng = np.random.default_rng(seed)
        self._e1 = np.zeros(self.num_channels, dtype=np.float64)
        self._e2 = np.zeros(self.num_channels, dtype=np.float64)

    def process(self, frames_ch: np.ndarray) -> np.ndarray:
        """Dither ``(N, C)`` frames into ``float64`` quantized PCM levels."""
        arr = np.asarray(frames_ch, dtype=np.float64)
        if self.mode == "none" or self.bit_depth is None or arr.shape[0] == 0:
            return np.ascontiguousarray(arr, dtype=np.float64)

        scale = float(1 << (self.bit_depth - 1))
        lo_int = -scale
        hi_int = scale - 1.0
        scaled = arr * scale
        tpdf_lsb = self._rng.uniform(-0.5, 0.5, size=scaled.shape) + self._rng.uniform(
            -0.5, 0.5, size=scaled.shape
        )

        if self.mode == "tpdf":
            quantized = np.clip(np.rint(scaled + tpdf_lsb), lo_int, hi_int)
        else:
            quantized = np.empty_like(scaled)
            for ch in range(scaled.shape[1]):
                q_ch, e1_new, e2_new = _noise_shape_channel_stateful(
                    scaled[:, ch],
                    tpdf_lsb[:, ch],
                    lo_int,
                    hi_int,
                    float(self._e1[ch]),
                    float(self._e2[ch]),
                )
                quantized[:, ch] = q_ch
                self._e1[ch] = e1_new
                self._e2[ch] = e2_new

        return np.ascontiguousarray(quantized / scale, dtype=np.float64)
