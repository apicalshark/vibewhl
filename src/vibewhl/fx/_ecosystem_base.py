"""Private shared validation, sanitization, blend, and callable helpers for ecosystem FX modules.

All helpers keep ``scipy`` out of top-level imports and raise
:class:`ParameterValidationError` with ``code="invalid_fx_parameter"``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import ParameterValidationError

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "_CallableFX",
    "_blend",
    "_sanitize_stereo",
    "_validate_choice",
    "_validate_finite",
    "_validate_int",
]


def _validate_finite(
    name: str, value: float, lo: float | None = None, hi: float | None = None
) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ParameterValidationError(
            f"{name} must be finite, got {value!r}",
            code="invalid_fx_parameter",
        )
    if lo is not None and val < lo:
        raise ParameterValidationError(
            f"{name} must be >= {lo}, got {val}",
            code="invalid_fx_parameter",
        )
    if hi is not None and val > hi:
        raise ParameterValidationError(
            f"{name} must be <= {hi}, got {val}",
            code="invalid_fx_parameter",
        )
    return val


def _validate_int(name: str, value: int, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ParameterValidationError(
            f"{name} must be an integer, got {value!r}",
            code="invalid_fx_parameter",
        )
    iv = int(value)
    if iv < lo or iv > hi:
        raise ParameterValidationError(
            f"{name} must be in [{lo}, {hi}], got {iv}",
            code="invalid_fx_parameter",
        )
    return iv


def _validate_choice(name: str, value: str, choices: Sequence[str]) -> str:
    norm = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if norm not in choices:
        raise ParameterValidationError(
            f"{name} must be one of {choices}, got {value!r}",
            code="invalid_fx_parameter",
        )
    return norm


def _sanitize_stereo(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _blend(dry: np.ndarray, wet: np.ndarray, mix: float) -> AudioBuffer:
    m = float(np.clip(mix, 0.0, 1.0))
    return AudioBuffer(_sanitize_stereo((1.0 - m) * dry + m * wet))


class _CallableFX:
    """Mixin delegating ``__call__(buf)`` to ``process(buf)`` for single-buffer FX."""

    if TYPE_CHECKING:

        def process(self, buf: AudioBuffer) -> AudioBuffer: ...

    def __call__(self, buf: AudioBuffer) -> AudioBuffer:
        return self.process(buf)
