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
    "_TailPreservingFX",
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


class _TailPreservingFX(_CallableFX):
    """Mixin for spatial/time-based FX that expose ``preserve_tail`` and ``tail_sec``.

    Delegates tail resolution, dry zero-padding, and wet raised-cosine fade-out
    to :mod:`vibewhl.core.dsp`.
    """

    if TYPE_CHECKING:
        preserve_tail: bool
        tail_sec: float | None

    def _validate_tail_params(self, *, max_tail_sec: float = 16.0) -> None:
        self.preserve_tail = bool(self.preserve_tail)
        if self.tail_sec is not None:
            self.tail_sec = _validate_finite(
                "tail_sec", self.tail_sec, 0.0, max_tail_sec
            )

    def _resolve_tail_plan(
        self,
        n: int,
        *,
        natural_tail_samples: int,
        sr: int,
        is_iir: bool = False,
        max_tail_sec: float = 16.0,
    ) -> tuple[int, bool]:
        from vibewhl.core.dsp import resolve_tail_samples

        return resolve_tail_samples(
            n,
            natural_tail_samples=natural_tail_samples,
            preserve_tail=self.preserve_tail,
            tail_sec=self.tail_sec,
            is_iir=is_iir,
            sample_rate=sr,
            max_tail_sec=max_tail_sec,
        )

    def _resolve_tail_samples(
        self,
        default_tail_s: float,
        sr: int,
        *,
        max_tail_sec: float = 16.0,
    ) -> int:
        """Return tail extension length in samples (0 when ``preserve_tail=False``)."""
        if not self.preserve_tail:
            return 0
        out_n, _ = self._resolve_tail_plan(
            0,
            natural_tail_samples=round(max(0.0, float(default_tail_s)) * sr),
            sr=sr,
            is_iir=True,
            max_tail_sec=max_tail_sec,
        )
        return out_n

    @staticmethod
    def _pad_dry_for_tail(dry: np.ndarray, out_len: int) -> np.ndarray:
        from vibewhl.core.dsp import pad_dry_to_length

        if out_len <= dry.shape[1]:
            return dry[:, :out_len]
        return pad_dry_to_length(dry, out_len)

    @staticmethod
    def _apply_tail_fade(
        wet: np.ndarray, sr: int, *, fade_ms: float = 20.0
    ) -> np.ndarray:
        from vibewhl.core.dsp import apply_tail_fade_out

        return apply_tail_fade_out(wet, fade_ms=fade_ms, sample_rate=sr)
