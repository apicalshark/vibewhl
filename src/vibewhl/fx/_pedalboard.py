"""Shared Pedalboard execution helper with short-buffer padding."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from pedalboard import Pedalboard

from vibewhl.core.buffer import SAMPLE_RATE

_MIN_SAFE_SAMPLES = 4


def run_pedalboard(
    board_or_plugins: Pedalboard | Sequence[Any],
    audio: np.ndarray,
    sample_rate: float = SAMPLE_RATE,
    *,
    reset: bool = True,
) -> np.ndarray:
    """Run a Pedalboard or plugin sequence on a ``(channels, samples)`` array.

    Pedalboard infers the channel axis as the smaller dimension of a 2D array,
    causing square ``(2, 2)`` stereo buffers to raise ``RuntimeError``.  Arrays
    with ``shape[1] <= 2`` are zero-padded to 4 samples before processing and
    trimmed back to their original length afterward.
    """
    arr = np.asarray(audio, dtype=np.float32)
    n = int(arr.shape[1])
    if n == 0:
        return np.zeros((arr.shape[0], 0), dtype=np.float32)

    board = (
        board_or_plugins
        if isinstance(board_or_plugins, Pedalboard)
        else Pedalboard(list(board_or_plugins))
    )

    if n <= 2:
        padded = np.pad(arr, ((0, 0), (0, _MIN_SAFE_SAMPLES - n)), mode="constant")
        out = board(padded, sample_rate, reset=reset)
        return np.ascontiguousarray(out[:, :n], dtype=np.float32)

    out = board(arr, sample_rate, reset=reset)
    return np.asarray(out, dtype=np.float32)
