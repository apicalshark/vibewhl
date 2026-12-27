"""Multichannel audio buffer for Ambisonics (FOA AmbiX/FuMa) and 5.1/7.1 surround workflows.

Keeps canonical stereo ``AudioBuffer`` untouched (ADR 0001) while providing a
strictly validated ``(C, N)`` 48 kHz ``float32`` container and multichannel WAV I/O.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.errors import (
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)


class ChannelLayout(StrEnum):
    """Supported multichannel spatial audio layouts."""

    FOA_AMBIX = "foa_ambix"
    FOA_FUMA = "foa_fuma"
    SURROUND_5_1 = "surround_5_1"
    SURROUND_7_1 = "surround_7_1"
    TRUE_STEREO_IR = "true_stereo_ir"


LAYOUT_CHANNELS: dict[ChannelLayout, tuple[str, ...]] = {
    ChannelLayout.FOA_AMBIX: ("W", "Y", "Z", "X"),
    ChannelLayout.FOA_FUMA: ("W", "X", "Y", "Z"),
    ChannelLayout.SURROUND_5_1: ("L", "R", "C", "LFE", "Ls", "Rs"),
    ChannelLayout.SURROUND_7_1: ("L", "R", "C", "LFE", "Ls", "Rs", "Lrs", "Rrs"),
    ChannelLayout.TRUE_STEREO_IR: ("LL", "LR", "RL", "RR"),
}


def resolve_channel_layout(layout: ChannelLayout | str) -> ChannelLayout:
    """Validate and convert a layout enum or string to :class:`ChannelLayout`."""
    if isinstance(layout, ChannelLayout):
        return layout
    norm = str(layout).strip().lower()
    for member in ChannelLayout:
        if member.value == norm or member.name.lower() == norm:
            return member
    valid = tuple(m.value for m in ChannelLayout)
    raise ParameterValidationError(
        f"Unknown channel layout {layout!r}; expected one of {valid}",
        parameter="layout",
        value=layout,
    )


class MultichannelBuffer:
    """Validated multichannel audio buffer enforcing shape ``(C, N)``, ``float32``, and 48000 Hz."""

    __slots__ = ("_data", "_layout", "_sample_rate")

    def __init__(
        self,
        data: np.ndarray,
        *,
        layout: ChannelLayout | str,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        resolved = resolve_channel_layout(layout)
        expected_ch = len(LAYOUT_CHANNELS[resolved])
        if int(sample_rate) != SAMPLE_RATE:
            raise ParameterValidationError(
                f"MultichannelBuffer requires sample_rate={SAMPLE_RATE}, got {sample_rate}",
                parameter="sample_rate",
                value=sample_rate,
            )
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != expected_ch:
            raise ParameterValidationError(
                f"MultichannelBuffer({resolved.value}) requires shape ({expected_ch}, N), "
                f"got {arr.shape}",
                parameter="data",
                value=arr.shape,
            )
        if not np.all(np.isfinite(arr)):
            raise ParameterValidationError(
                "MultichannelBuffer contains NaN or Inf samples.",
                parameter="data",
            )
        owned = np.array(arr, dtype=np.float32, copy=True, order="C")
        owned.setflags(write=False)
        self._data: np.ndarray = owned
        self._layout: ChannelLayout = resolved
        self._sample_rate: int = SAMPLE_RATE

    @property
    def data(self) -> np.ndarray:
        """Underlying ``(C, N)`` contiguous ``float32`` array."""
        return self._data

    @property
    def layout(self) -> ChannelLayout:
        """Spatial channel layout."""
        return self._layout

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Ordered channel names for this layout."""
        return LAYOUT_CHANNELS[self._layout]

    @property
    def num_channels(self) -> int:
        return int(self._data.shape[0])

    @property
    def num_samples(self) -> int:
        return int(self._data.shape[1])

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def duration_seconds(self) -> float:
        return float(self._data.shape[1]) / float(self._sample_rate)

    @classmethod
    def silence(
        cls, layout: ChannelLayout | str, num_samples: int
    ) -> MultichannelBuffer:
        """Create a silent ``MultichannelBuffer`` of length ``num_samples``."""
        resolved = resolve_channel_layout(layout)
        if num_samples < 0:
            raise ParameterValidationError(
                f"num_samples must be >= 0, got {num_samples}",
                parameter="num_samples",
                value=num_samples,
            )
        n_ch = len(LAYOUT_CHANNELS[resolved])
        return cls(
            np.zeros((n_ch, int(num_samples)), dtype=np.float32), layout=resolved
        )

    def to_frames_channels(self) -> np.ndarray:
        """Transpose ``(C, N)`` to ``(N, C)`` for ``soundfile`` / ``soxr``."""
        return np.ascontiguousarray(self._data.T, dtype=np.float32)

    @classmethod
    def from_frames_channels(
        cls,
        frames_channels: np.ndarray,
        *,
        layout: ChannelLayout | str,
        sample_rate: int = SAMPLE_RATE,
    ) -> MultichannelBuffer:
        """Construct from ``(N, C)`` interleaved frames."""
        arr = np.asarray(frames_channels, dtype=np.float32)
        if arr.ndim != 2:
            raise ParameterValidationError(
                f"Expected 2D (N, C) array, got shape {arr.shape}",
                parameter="frames_channels",
                value=arr.shape,
            )
        return cls(arr.T, layout=layout, sample_rate=sample_rate)

    def channel(self, index_or_name: int | str) -> np.ndarray:
        """Return 1D ``float32`` view of a single channel by index or canonical name."""
        if isinstance(index_or_name, str):
            names = self.channel_names
            if index_or_name not in names:
                raise ParameterValidationError(
                    f"Unknown channel {index_or_name!r} for layout {self._layout.value}; "
                    f"expected one of {names}",
                    parameter="channel",
                    value=index_or_name,
                )
            idx = names.index(index_or_name)
            return self._data[idx]
        idx = int(index_or_name)
        if not (0 <= idx < self.num_channels):
            raise ParameterValidationError(
                f"Channel index {idx} out of range 0..{self.num_channels - 1}",
                parameter="channel",
                value=idx,
            )
        return self._data[idx]

    def pad_or_trim(self, num_samples: int) -> MultichannelBuffer:
        """Return a buffer of exact length ``num_samples`` (zero-padded or trimmed)."""
        if num_samples < 0:
            raise ParameterValidationError(
                f"num_samples must be >= 0, got {num_samples}",
                parameter="num_samples",
                value=num_samples,
            )
        n = int(num_samples)
        if self.num_samples == n:
            return MultichannelBuffer(self._data.copy(), layout=self._layout)
        if self.num_samples > n:
            return MultichannelBuffer(self._data[:, :n].copy(), layout=self._layout)
        out = np.zeros((self.num_channels, n), dtype=np.float32)
        out[:, : self.num_samples] = self._data
        return MultichannelBuffer(out, layout=self._layout)

    def apply_gain_db(self, gain_db: float) -> MultichannelBuffer:
        """Return a copy scaled by ``gain_db``."""
        g = validate_finite_float("gain_db", gain_db)
        try:
            linear = float(10.0 ** (g / 20.0))
        except OverflowError as exc:
            if self.num_samples == 0 or not np.any(self._data):
                return MultichannelBuffer(self._data.copy(), layout=self._layout)
            raise ParameterValidationError(
                "MultichannelBuffer contains NaN or Inf samples.",
                parameter="gain_db",
                value=gain_db,
            ) from exc
        if linear <= 1.0:
            scaled = (self._data * np.float32(linear)).astype(np.float32)
            return MultichannelBuffer(scaled, layout=self._layout)
        with np.errstate(over="ignore", invalid="ignore"):
            scale32 = np.float32(linear)
            if not np.isfinite(scale32):
                if self.num_samples == 0 or not np.any(self._data):
                    return MultichannelBuffer(self._data.copy(), layout=self._layout)
                raise ParameterValidationError(
                    "MultichannelBuffer contains NaN or Inf samples.",
                    parameter="gain_db",
                    value=gain_db,
                )
            scaled = (self._data * scale32).astype(np.float32)
        return MultichannelBuffer(scaled, layout=self._layout)

    def save_wav(self, path: str | Path, *, subtype: str = "PCM_24") -> Path:
        """Export multichannel WAV file via ``soundfile``."""
        import soundfile as sf

        if not np.all(np.isfinite(self._data)):
            raise ParameterValidationError(
                "MultichannelBuffer contains NaN or Inf samples.",
                parameter="data",
            )
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(
            str(dest), self.to_frames_channels(), self._sample_rate, subtype=subtype
        )
        return dest

    @classmethod
    def load_wav(
        cls, path: str | Path, *, layout: ChannelLayout | str
    ) -> MultichannelBuffer:
        """Load a multichannel WAV file via ``soundfile`` (resampling to 48 kHz if needed)."""
        import soundfile as sf

        src = Path(path)
        frames, sr = sf.read(str(src), dtype="float32", always_2d=True)
        if not np.all(np.isfinite(frames)):
            raise ParameterValidationError(
                f"Multichannel WAV '{src}' contains NaN or Inf samples.",
                parameter="data",
            )
        if int(sr) != SAMPLE_RATE:
            import soxr

            frames = soxr.resample(frames, int(sr), SAMPLE_RATE, quality="VHQ").astype(
                np.float32
            )
        return cls.from_frames_channels(frames, layout=layout, sample_rate=SAMPLE_RATE)


def validate_multichannel_buffer(
    value: Any, *, parameter: str = "buf"
) -> MultichannelBuffer:
    """Validate that ``value`` is a :class:`MultichannelBuffer` (never a raw ndarray)."""
    if not isinstance(value, MultichannelBuffer):
        raise TypeValidationError(
            f"{parameter} must be a MultichannelBuffer, got {type(value).__name__}. "
            "Wrap raw NumPy arrays with MultichannelBuffer(arr, layout=...).",
            parameter=parameter,
        )
    return value


__all__ = [
    "LAYOUT_CHANNELS",
    "ChannelLayout",
    "MultichannelBuffer",
    "resolve_channel_layout",
    "validate_multichannel_buffer",
]
