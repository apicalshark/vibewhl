"""Canonical 48 kHz, float32, stereo (2, N) AudioBuffer."""

from __future__ import annotations

import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

SAMPLE_RATE: int = 48000
CHANNELS: int = 2


def validate_m4a_export(
    *,
    bitrate: str = "320k",
    codec: str = "aac",
    max_peak_dbfs: float | None = None,
) -> str:
    """Validate M4A export arguments and ffmpeg availability, returning the ffmpeg path."""
    if not isinstance(bitrate, str) or not bitrate.strip() or bitrate.strip().startswith("-"):
        raise ValueError(f"Invalid bitrate: {bitrate!r}")
    if not isinstance(codec, str) or not codec.strip() or codec.strip().startswith("-"):
        raise ValueError(f"Invalid codec: {codec!r}")
    if max_peak_dbfs is not None:
        if isinstance(max_peak_dbfs, bool) or not isinstance(
            max_peak_dbfs, (int, float, np.floating)
        ):
            raise ValueError(f"Invalid max_peak_dbfs: {max_peak_dbfs!r}")
        if not np.isfinite(float(max_peak_dbfs)):
            raise ValueError(f"Invalid max_peak_dbfs: {max_peak_dbfs!r}")
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError(
            "ffmpeg executable not found on PATH; required for .m4a export. "
            "Install ffmpeg (e.g., 'brew install ffmpeg' or 'apt install ffmpeg') "
            "or disable M4A export with export_m4a=False."
        )
    return ffmpeg_bin


validate_m4a_export_options = validate_m4a_export


def compute_m4a_peak_trim_db(
    buf: AudioBuffer, max_peak_dbfs: float | None
) -> float:
    """Return attenuation in dB (<= 0.0) required to cap `buf` sample peak at `max_peak_dbfs`."""
    if max_peak_dbfs is None or buf.num_samples == 0:
        return 0.0
    peak = float(np.max(np.abs(buf.data)))
    if peak <= 1e-9:
        return 0.0
    ceil = float(10.0 ** (float(max_peak_dbfs) / 20.0))
    if peak <= ceil:
        return 0.0
    return float(20.0 * np.log10(ceil / peak))
class AudioBuffer:
    """Canonical stereo audio buffer enforcing shape (2, N), float32, and 48000 Hz."""

    __slots__ = ("_data", "_frames_channels", "sample_rate")

    def __init__(self, data: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(
                f"AudioBuffer requires sample_rate={SAMPLE_RATE}, got {sample_rate}. "
                "Use AudioBuffer.from_array() to resample."
            )
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != CHANNELS:
            raise ValueError(
                f"AudioBuffer requires shape (2, N), got {arr.shape}. "
                "Use AudioBuffer.from_array() or from_frames_channels()."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("AudioBuffer contains NaN or Inf samples.")
        self._data: np.ndarray = np.ascontiguousarray(arr, dtype=np.float32)
        self.sample_rate: int = SAMPLE_RATE
        self._frames_channels: np.ndarray | None = None

    @classmethod
    def _from_trusted(cls, data: np.ndarray) -> AudioBuffer:
        """Internal fast-path constructor for validated finite float32 (2, N) arrays."""
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != CHANNELS:
            raise ValueError(
                f"AudioBuffer requires shape (2, N), got {arr.shape}. "
                "Use AudioBuffer.from_array() or from_frames_channels()."
            )
        obj = cls.__new__(cls)
        obj._data = np.ascontiguousarray(arr, dtype=np.float32)
        obj.sample_rate = SAMPLE_RATE
        obj._frames_channels = None
        return obj

    def as_readonly(self) -> AudioBuffer:
        """Mark this buffer read-only in-place and return self for zero-copy sharing."""
        if self._data.flags.writeable:
            self._data.setflags(write=False)
        return self

    @property
    def data(self) -> np.ndarray:
        """Underlying C-contiguous float32 array of shape (2, num_samples)."""
        return self._data

    @property
    def shape(self) -> tuple[int, int]:
        return (self._data.shape[0], self._data.shape[1])

    @property
    def num_samples(self) -> int:
        return int(self._data.shape[1])

    @property
    def duration_seconds(self) -> float:
        return self.num_samples / float(self.sample_rate)

    def to_frames_channels(self, *, contiguous: bool = True) -> np.ndarray:
        """Return (N, 2) float32 view or C-contiguous copy for soundfile, pyloudnorm, and soxr.

        When ``contiguous=False``, returns a zero-copy transposed view ``self._data.T``.
        When ``contiguous=True`` (default) and the buffer is read-only, caches the
        contiguous transposed array so repeated exports and metering reuse it.
        """
        if not contiguous:
            return self._data.T
        if not self._data.flags.writeable and self._frames_channels is not None:
            return self._frames_channels
        arr = np.ascontiguousarray(self._data.T, dtype=np.float32)
        if not self._data.flags.writeable:
            arr.setflags(write=False)
            self._frames_channels = arr
        return arr

    @classmethod
    def silence(cls, num_samples: int) -> AudioBuffer:
        """Create a silent stereo buffer of length `num_samples`."""
        if num_samples < 0:
            raise ValueError(f"num_samples must be >= 0, got {num_samples}")
        return cls._from_trusted(np.zeros((CHANNELS, num_samples), dtype=np.float32))

    @classmethod
    def from_array(
        cls,
        data: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        *,
        channels_last: bool = False,
    ) -> AudioBuffer:
        """Normalize mono/stereo and arbitrary sample rates into canonical (2, N) float32 @ 48 kHz."""
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 1:
            frames_ch = np.stack([arr, arr], axis=1)
        elif arr.ndim == 2:
            if channels_last:
                frames_ch = arr
            elif arr.shape[0] in (1, 2):
                frames_ch = arr.T
            elif arr.shape[1] in (1, 2):
                frames_ch = arr
            else:
                raise ValueError(f"Cannot infer channel axis for shape {arr.shape}")

            if frames_ch.shape[1] == 1:
                frames_ch = np.repeat(frames_ch, 2, axis=1)
            elif frames_ch.shape[1] != 2:
                raise ValueError(f"Expected 1 or 2 channels, got {frames_ch.shape[1]}")
        else:
            raise ValueError(f"Expected 1D or 2D audio array, got {arr.ndim}D")

        if sample_rate != SAMPLE_RATE and frames_ch.shape[0] > 0:
            frames_ch = soxr.resample(
                np.ascontiguousarray(frames_ch, dtype=np.float32),
                sample_rate,
                SAMPLE_RATE,
                quality="VHQ",
            )

        return cls(np.ascontiguousarray(frames_ch.T, dtype=np.float32))

    @classmethod
    def from_frames_channels(cls, data: np.ndarray, sample_rate: int = SAMPLE_RATE) -> AudioBuffer:
        """Construct from a channel-last (N, C) array."""
        return cls.from_array(data, sample_rate=sample_rate, channels_last=True)

    @classmethod
    def load_wav(cls, path: str | Path) -> AudioBuffer:
        """Read an audio file via soundfile and normalize to canonical AudioBuffer."""
        frames_ch, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return cls.from_frames_channels(frames_ch, sample_rate=int(sr))

    def save_wav(self, path: str | Path, subtype: str = "PCM_24") -> Path:
        """Write stereo WAV via soundfile."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), self.to_frames_channels(), self.sample_rate, subtype=subtype)
        return out

    def save_m4a(
        self,
        path: str | Path,
        *,
        bitrate: str = "320k",
        codec: str = "aac",
        max_peak_dbfs: float | None = None,
    ) -> Path:
        """Write stereo M4A (AAC) via ffmpeg with optional explicit peak headroom trim."""
        ffmpeg_bin = validate_m4a_export(
            bitrate=bitrate,
            codec=codec,
            max_peak_dbfs=max_peak_dbfs,
        )
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        frames = self.to_frames_channels()
        if max_peak_dbfs is not None and frames.size > 0:
            peak = float(np.max(np.abs(frames)))
            ceil = float(10.0 ** (float(max_peak_dbfs) / 20.0))
            if peak > ceil and peak > 1e-9:
                scale = ceil / peak
                trim_db = float(20.0 * np.log10(scale))
                peak_db = float(20.0 * np.log10(peak))
                frames = frames * np.float32(scale)
                warnings.warn(
                    f"AudioBuffer.save_m4a trimmed sample peak from {peak_db:.2f} dBFS "
                    f"to {float(max_peak_dbfs):.2f} dBFS ({trim_db:.2f} dB attenuation).",
                    UserWarning,
                    stacklevel=2,
                )
        pcm = np.ascontiguousarray(frames, dtype="<f4").tobytes()
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(self.sample_rate),
            "-ac",
            str(CHANNELS),
            "-i",
            "pipe:0",
            "-c:a",
            codec,
            "-b:a",
            bitrate,
            *(["-aac_pns", "0", "-cutoff", "18000"] if codec == "aac" else []),
            "-movflags",
            "+faststart",
            "-f",
            "ipod",
            str(out),
        ]
        proc = subprocess.run(cmd, input=pcm, capture_output=True, check=False)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg .m4a encoding failed (exit {proc.returncode}): {err}")
        return out

    def apply_gain_db(self, gain_db: float) -> AudioBuffer:
        """Return a new AudioBuffer scaled by `gain_db`."""
        linear = float(10.0 ** (gain_db / 20.0))
        scaled = self._data * np.float32(linear)
        if np.isfinite(gain_db) and linear <= 1.0:
            return AudioBuffer._from_trusted(scaled)
        return AudioBuffer(scaled)

    def peak_dbfs(self) -> float:
        """Return sample peak level in dBFS (`-120.0` for digital silence)."""
        if self.num_samples == 0:
            return -120.0
        peak = float(np.max(np.abs(self._data)))
        return -120.0 if peak <= 1e-12 else float(20.0 * np.log10(peak))

    def rms_dbfs(self) -> float:
        """Return stereo RMS level in dBFS (`-120.0` for digital silence)."""
        if self.num_samples == 0:
            return -120.0
        rms = float(np.sqrt(np.mean(self._data.astype(np.float64) ** 2)))
        return -120.0 if rms <= 1e-12 else float(20.0 * np.log10(rms))

    def apply_pan(self, pan: float) -> AudioBuffer:
        """Apply constant-power stereo panning (`-1.0` = hard L, `0.0` = center, `+1.0` = hard R)."""
        p = float(np.clip(pan, -1.0, 1.0))
        if abs(p) < 1e-6:
            return AudioBuffer._from_trusted(self._data.copy())
        angle = (p + 1.0) * (np.pi / 4.0)
        gain_l = float(np.cos(angle) * np.sqrt(2.0))
        gain_r = float(np.sin(angle) * np.sqrt(2.0))
        out = self._data.copy()
        out[0] *= gain_l
        out[1] *= gain_r
        return AudioBuffer(out)

    def apply_width(
        self, width: float, *, mono_below_hz: float | None = None
    ) -> AudioBuffer:
        """Adjust Mid/Side stereo width (`0.0` = mono, `1.0` = original, `2.0` = wide).

        When ``mono_below_hz`` is specified, splits the signal with a causal
        4th-order Linkwitz-Riley (LR4) crossover at ``mono_below_hz``, sums the
        low band to mono so sub-bass remains phase-coherent, and applies stereo
        width scaling only to the high band.
        """
        w = float(np.clip(width, 0.0, 2.5))
        if self.num_samples == 0:
            return AudioBuffer._from_trusted(self._data.copy())
        if mono_below_hz is None:
            if abs(w - 1.0) < 1e-6:
                return AudioBuffer._from_trusted(self._data.copy())
            mid = 0.5 * (self._data[0] + self._data[1])
            side = 0.5 * (self._data[0] - self._data[1]) * w
            return AudioBuffer(np.vstack([mid + side, mid - side]))

        from scipy import signal

        fc = float(np.clip(mono_below_hz, 20.0, SAMPLE_RATE * 0.45))
        x = self._data.astype(np.float64)
        sos_lp = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        sos_hp = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
        low = signal.sosfilt(sos_lp, signal.sosfilt(sos_lp, x, axis=1), axis=1)
        high = signal.sosfilt(sos_hp, signal.sosfilt(sos_hp, x, axis=1), axis=1)

        low_mid = 0.5 * (low[0] + low[1])
        low_mono = np.vstack([low_mid, low_mid])

        hi_mid = 0.5 * (high[0] + high[1])
        hi_side = 0.5 * (high[0] - high[1]) * w
        hi_wide = np.vstack([hi_mid + hi_side, hi_mid - hi_side])
        return AudioBuffer((low_mono + hi_wide).astype(np.float32))

    def pad_or_trim(self, num_samples: int) -> AudioBuffer:
        """Return a buffer of exact length `num_samples` (zero-padded or trimmed)."""
        if num_samples < 0:
            raise ValueError(f"num_samples must be >= 0, got {num_samples}")
        if self.num_samples == num_samples:
            if not self._data.flags.writeable:
                return self
            return AudioBuffer._from_trusted(self._data.copy())
        if self.num_samples > num_samples:
            return AudioBuffer._from_trusted(self._data[:, :num_samples].copy())
        out = np.zeros((CHANNELS, num_samples), dtype=np.float32)
        out[:, : self.num_samples] = self._data
        return AudioBuffer._from_trusted(out)

    def layer(
        self: AudioBuffer | list[AudioBuffer] | tuple[AudioBuffer, ...],
        other: AudioBuffer | None = None,
        *others: AudioBuffer,
        weights: list[float] | tuple[float, ...] | None = None,
        gains_db: list[float] | tuple[float, ...] | None = None,
        weight: float = 1.0,
        gain: float | None = None,
        gain_db: float = 0.0,
    ) -> AudioBuffer:
        """Weighted same-offset blend of equal-or-unequal length buffers (no auto-normalization).

        Forms (all equivalent for two buffers): ``AudioBuffer.layer([a, b], weights=[0.72, 0.38])``,
        ``AudioBuffer.layer(a, b, weights=[0.72, 0.38])``, ``a.layer(b, weights=[0.72, 0.38])``.
        Without ``weights``/``gains_db`` this buffer keeps weight ``1.0`` and each other buffer
        is scaled by ``gain`` (linear, default ``weight``) or ``gain_db`` (mix()-consistent).
        Shorter buffers are zero-padded to the longest; output length is that maximum.
        Replaces raw ``AudioBuffer(a.data * 0.72 + b.data * 0.38)`` NumPy blends.
        """
        buffers: list[AudioBuffer] = []
        if isinstance(self, (list, tuple)):
            for buf in self:
                if not isinstance(buf, AudioBuffer):
                    raise TypeError(f"layer() expected AudioBuffer, got {type(buf).__name__}")
                buffers.append(buf)
        elif isinstance(self, AudioBuffer):
            buffers.append(self)
        else:
            raise TypeError(f"layer() expected AudioBuffer(s), got {type(self).__name__}")
        for buf in (other, *others):
            if buf is None:
                continue
            if not isinstance(buf, AudioBuffer):
                raise TypeError(f"layer() expected AudioBuffer, got {type(buf).__name__}")
            buffers.append(buf)
        if not buffers:
            raise ValueError("layer() requires at least one AudioBuffer")
        if weights is not None and gains_db is not None:
            raise ValueError("layer(): pass either weights or gains_db, not both")
        if (weights is not None or gains_db is not None) and (
            abs(weight - 1.0) > 1e-12 or gain is not None or abs(gain_db) > 1e-12
        ):
            raise ValueError("layer(): weight/gain/gain_db cannot be combined with weights or gains_db")
        n = len(buffers)
        if weights is not None:
            if len(weights) != n:
                raise ValueError(f"layer(): {len(weights)} weights for {n} buffers")
            scales = [float(w) for w in weights]
        elif gains_db is not None:
            if len(gains_db) != n:
                raise ValueError(f"layer(): {len(gains_db)} gains_db for {n} buffers")
            scales = [float(10.0 ** (float(g) / 20.0)) for g in gains_db]
        else:
            other_scale = float(gain) if gain is not None else float(weight) * float(10.0 ** (gain_db / 20.0))
            scales = [1.0] + [other_scale] * (n - 1)
        total = max(b.num_samples for b in buffers)
        out = np.zeros((CHANNELS, total), dtype=np.float32)
        for buf, scale in zip(buffers, scales, strict=True):
            if scale != 0.0 and buf.num_samples:
                out[:, : buf.num_samples] += buf.data * np.float32(scale)
        return AudioBuffer(out)

    def mix(self, other: AudioBuffer, offset_samples: int = 0, gain_db: float = 0.0) -> AudioBuffer:
        """Sum `other` into a copy of this buffer starting at `offset_samples`."""
        if offset_samples < 0:
            raise ValueError(f"offset_samples must be >= 0, got {offset_samples}")
        total = max(self.num_samples, offset_samples + other.num_samples)
        out = np.zeros((CHANNELS, total), dtype=np.float32)
        out[:, : self.num_samples] = self._data
        scale = float(10.0 ** (gain_db / 20.0))
        end = offset_samples + other.num_samples
        out[:, offset_samples:end] += other.data * scale
        return AudioBuffer(out)
