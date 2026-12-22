"""Canonical 48 kHz, float32, stereo (2, N) AudioBuffer."""

from __future__ import annotations

import re
import shutil
import subprocess
import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
import soxr

SAMPLE_RATE: int = 48000
CHANNELS: int = 2

ClipGuard = Literal["warn", "limit", "raise", "none"]
DitherMode = Literal["auto", "tpdf", "none"]

_FLOAT_WAV_SUBTYPES: frozenset[str] = frozenset({"FLOAT", "DOUBLE"})
_PCM_SUBTYPE_BITS: dict[str, int] = {
    "PCM_S8": 8,
    "PCM_U8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
}
_VALID_CLIP_GUARDS: frozenset[str] = frozenset({"warn", "limit", "raise", "none"})
_VALID_DITHER_MODES: frozenset[str] = frozenset({"auto", "tpdf", "none"})
_BITRATE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kKmM])?\s*$")


def _validate_wav_export_options(clip_guard: str, dither: str) -> None:
    if clip_guard not in _VALID_CLIP_GUARDS:
        valid = ", ".join(sorted(_VALID_CLIP_GUARDS))
        raise ValueError(f"Invalid clip_guard {clip_guard!r}; expected one of: {valid}")
    if dither not in _VALID_DITHER_MODES:
        valid = ", ".join(sorted(_VALID_DITHER_MODES))
        raise ValueError(f"Invalid dither {dither!r}; expected one of: {valid}")


def _measure_true_peak_linear(
    frames_ch: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    oversample: int = 4,
    quality: str = "VHQ",
) -> float:
    """Return linear oversampled true peak of a channel-last (N, C) array.

    The signal is reflection-padded before resampling (and the pad trimmed after)
    so soxr's zero-boundary step cannot manufacture spurious edge peaks.
    """
    n = frames_ch.shape[0]
    if n == 0 or frames_ch.size == 0:
        return 0.0
    pad = int(min(8192, max(0, n - 1))) if oversample > 1 and n > 1 else 0
    work = (
        np.pad(frames_ch, ((pad, pad), (0, 0)), mode="reflect")
        if pad
        else frames_ch
    )
    if oversample > 1:
        os_audio = soxr.resample(
            np.ascontiguousarray(work, dtype=np.float32),
            sample_rate,
            sample_rate * oversample,
            quality=quality,
        )
        if pad:
            os_audio = os_audio[pad * oversample : len(os_audio) - pad * oversample]
    else:
        os_audio = work
    return max(float(os_audio.max()), float(-os_audio.min()))


def _parse_bitrate_kbps(bitrate: str) -> float | None:
    match = _BITRATE_RE.match(bitrate)
    if match is None:
        return None
    value = float(match.group(1))
    unit = match.group(2)
    if unit in ("k", "K"):
        return value
    if unit in ("m", "M"):
        return value * 1000.0
    return value / 1000.0


def _resolve_aac_cutoff_hz(bitrate: str, cutoff_hz: int | None) -> int | None:
    if cutoff_hz is not None:
        if isinstance(cutoff_hz, bool) or cutoff_hz <= 0:
            raise ValueError(f"cutoff_hz must be a positive integer, got {cutoff_hz!r}")
        return int(cutoff_hz)
    kbps = _parse_bitrate_kbps(bitrate)
    if kbps is None or kbps >= 256.0:
        return None
    if kbps >= 160.0:
        return 18000
    return 16000


class AudioBuffer:
    """Canonical stereo audio buffer enforcing shape (2, N), float32, and 48000 Hz."""

    __slots__ = ("_data", "sample_rate")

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

    def to_frames_channels(self) -> np.ndarray:
        """Return (N, 2) float32 view/copy for soundfile, pyloudnorm, and soxr."""
        return np.ascontiguousarray(self._data.T, dtype=np.float32)

    @classmethod
    def silence(cls, num_samples: int) -> AudioBuffer:
        """Create a silent stereo buffer of length `num_samples`."""
        if num_samples < 0:
            raise ValueError(f"num_samples must be >= 0, got {num_samples}")
        return cls(np.zeros((CHANNELS, num_samples), dtype=np.float32))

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

    def save_wav(
        self,
        path: str | Path,
        subtype: str = "PCM_24",
        *,
        clip_guard: ClipGuard = "warn",
        dither: DitherMode = "auto",
        dither_seed: int | None = None,
    ) -> Path:
        """Write stereo WAV via soundfile with optional integer clip guard and TPDF dither."""
        _validate_wav_export_options(clip_guard, dither)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)

        subtype_upper = subtype.upper()
        is_float_subtype = subtype_upper in _FLOAT_WAV_SUBTYPES
        frames = np.array(self.to_frames_channels(), dtype=np.float32, copy=True)

        if not is_float_subtype and frames.size > 0:
            bits = _PCM_SUBTYPE_BITS.get(subtype_upper)
            lsb = (1.0 / float(1 << (bits - 1))) if bits is not None else 0.0
            apply_dither = (
                (dither == "tpdf" and bits is not None)
                or (dither == "auto" and subtype_upper == "PCM_16")
            )

            abs_frames = np.abs(frames)
            clipped_count = int(np.count_nonzero(abs_frames > 1.0))
            if clipped_count > 0:
                peak = float(np.max(abs_frames))
                peak_dbfs = float(20.0 * np.log10(peak))
                msg = (
                    f"AudioBuffer.save_wav({out.name!r}, subtype={subtype!r}): "
                    f"peak {peak_dbfs:+.2f} dBFS exceeds 0 dBFS "
                    f"({clipped_count} clipped samples)"
                )
                if clip_guard == "warn":
                    warnings.warn(msg, UserWarning, stacklevel=2)
                elif clip_guard == "raise":
                    raise ValueError(msg)
                elif clip_guard == "limit":
                    ceil = min(1.0 - 2.0 * lsb, 1.0 - 1e-5) if lsb > 0.0 else 1.0 - 1e-5
                    frames = (frames.astype(np.float64) * (ceil / peak)).astype(np.float32)

            if apply_dither and lsb > 0.0:
                rng = np.random.default_rng(dither_seed)
                u1 = rng.random(frames.shape, dtype=np.float64)
                u2 = rng.random(frames.shape, dtype=np.float64)
                dithered = frames.astype(np.float64) + (u1 - u2) * lsb
                np.clip(dithered, -1.0, 1.0, out=dithered)
                sf.write(str(out), dithered, self.sample_rate, subtype=subtype)
                return out

        sf.write(str(out), frames, self.sample_rate, subtype=subtype)
        return out

    def save_m4a(
        self,
        path: str | Path,
        *,
        bitrate: str = "320k",
        codec: str = "aac",
        max_peak_dbfs: float | None = -2.8,
        cutoff_hz: int | None = None,
    ) -> Path:
        """Write stereo M4A (AAC) via ffmpeg with optional true-peak headroom trim."""
        if not bitrate or bitrate.startswith("-"):
            raise ValueError(f"Invalid bitrate: {bitrate!r}")
        if not codec or codec.startswith("-"):
            raise ValueError(f"Invalid codec: {codec!r}")
        resolved_cutoff_hz = (
            _resolve_aac_cutoff_hz(bitrate, cutoff_hz)
            if (codec == "aac" or cutoff_hz is not None)
            else None
        )
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError(
                "ffmpeg executable not found on PATH; required for .m4a export"
            )
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        frames = self.to_frames_channels().astype(np.float32, copy=True)
        if max_peak_dbfs is not None and frames.size > 0:
            peak = _measure_true_peak_linear(
                frames, sample_rate=self.sample_rate, oversample=4, quality="VHQ"
            )
            ceil = float(10.0 ** (max_peak_dbfs / 20.0))
            if peak > ceil and peak > 1e-9:
                scale = (ceil * (1.0 - 1e-6)) / peak
                frames = (frames.astype(np.float64) * scale).astype(np.float32)
        pcm = np.ascontiguousarray(frames, dtype="<f4").tobytes()
        codec_flags: list[str] = []
        if codec == "aac":
            codec_flags.extend(["-aac_pns", "0"])
        if resolved_cutoff_hz is not None:
            codec_flags.extend(["-cutoff", str(resolved_cutoff_hz)])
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
            *codec_flags,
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
        return AudioBuffer(self._data * linear)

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
            return AudioBuffer(self._data.copy())
        angle = (p + 1.0) * (np.pi / 4.0)
        gain_l = float(np.cos(angle) * np.sqrt(2.0))
        gain_r = float(np.sin(angle) * np.sqrt(2.0))
        out = self._data.copy()
        out[0] *= gain_l
        out[1] *= gain_r
        return AudioBuffer(out)

    def apply_width(self, width: float) -> AudioBuffer:
        """Adjust Mid/Side stereo width (`0.0` = mono, `1.0` = original, `2.0` = wide)."""
        w = float(np.clip(width, 0.0, 2.5))
        if abs(w - 1.0) < 1e-6:
            return AudioBuffer(self._data.copy())
        mid = 0.5 * (self._data[0] + self._data[1])
        side = 0.5 * (self._data[0] - self._data[1]) * w
        return AudioBuffer(np.vstack([mid + side, mid - side]))

    def pad_or_trim(self, num_samples: int) -> AudioBuffer:
        """Return a buffer of exact length `num_samples` (zero-padded or trimmed)."""
        if num_samples < 0:
            raise ValueError(f"num_samples must be >= 0, got {num_samples}")
        if self.num_samples == num_samples:
            return AudioBuffer(self._data.copy())
        if self.num_samples > num_samples:
            return AudioBuffer(self._data[:, :num_samples].copy())
        out = np.zeros((CHANNELS, num_samples), dtype=np.float32)
        out[:, : self.num_samples] = self._data
        return AudioBuffer(out)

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
