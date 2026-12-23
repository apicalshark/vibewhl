"""Canonical 48 kHz, float32, stereo (2, N) AudioBuffer."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal

import numpy as np
import soundfile as sf
import soxr

from vibewhl.core.dither import (
    DitherMode,
    dither_for_subtype,
    normalize_dither_mode,
    subtype_bit_depth,
)

if TYPE_CHECKING:
    from vibewhl.core.export import (
        ExportConfig,
        ExportFormat,
        ExportMetadata,
        ExportResult,
    )

SAMPLE_RATE: int = 48000
CHANNELS: int = 2
_MAX_AUDIO_SAMPLE_RATE: int = 768000
_LOAD_WAV_CHUNK_FRAMES: int = 65536
_UNSET: Any = object()

ClipGuard = Literal["warn", "limit", "raise", "none"]
FadeCurve = Literal["cosine", "linear", "equal_power", "exp"]
_VALID_CLIP_GUARDS: frozenset[str] = frozenset({"warn", "limit", "raise", "none"})
_VALID_FADE_CURVES: frozenset[str] = frozenset({"cosine", "linear", "equal_power", "exp"})
_FLOAT_WAV_SUBTYPES: frozenset[str] = frozenset({"FLOAT", "DOUBLE"})
_BITRATE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kKmM])?\s*$")
_EXP_FADE_K: float = 4.0


def _validate_fade_curve(curve: str) -> FadeCurve:
    if curve not in _VALID_FADE_CURVES:
        valid = ", ".join(sorted(_VALID_FADE_CURVES))
        raise ValueError(f"Invalid fade curve {curve!r}; expected one of: {valid}")
    return curve  # type: ignore[return-value]


def _validate_finite_float(name: str, value: float, *, min_value: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise TypeError(f"{name} must be a finite number, got {value!r}")
    v = float(value)
    if not np.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and v < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {v}")
    return v


def _fade_ramp(num_samples: int, curve: FadeCurve = "cosine") -> np.ndarray:
    """Return a 1D float64 fade-in ramp in [0, 1) of length `num_samples`."""
    _validate_fade_curve(curve)
    if num_samples <= 0:
        return np.empty(0, dtype=np.float64)
    t = np.arange(num_samples, dtype=np.float64) / float(num_samples)
    if curve == "cosine":
        return 0.5 - 0.5 * np.cos(np.pi * t)
    if curve == "linear":
        return t
    if curve == "equal_power":
        return np.sin(0.5 * np.pi * t)
    return np.expm1(_EXP_FADE_K * t) / np.expm1(_EXP_FADE_K)


def _crossfade_ramps(
    num_samples: int, curve: FadeCurve = "equal_power"
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(fade_out, fade_in)`` float32 ramps of length ``num_samples``."""
    _validate_fade_curve(curve)
    if num_samples <= 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty
    if num_samples == 1:
        t = np.array([0.5], dtype=np.float64)
    else:
        t = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
    if curve == "equal_power":
        fade_in = np.sin(0.5 * np.pi * t)
        fade_out = np.cos(0.5 * np.pi * t)
    elif curve == "linear":
        fade_in = t
        fade_out = 1.0 - t
    elif curve == "cosine":
        fade_in = 0.5 - 0.5 * np.cos(np.pi * t)
        fade_out = 0.5 + 0.5 * np.cos(np.pi * t)
    else:
        fade_in = np.expm1(_EXP_FADE_K * t) / np.expm1(_EXP_FADE_K)
        fade_out = fade_in[::-1].copy()
    return fade_out.astype(np.float32), fade_in.astype(np.float32)


def _validate_wav_export_options(clip_guard: str, dither: DitherMode | bool | str) -> None:
    if not isinstance(clip_guard, str) or clip_guard not in _VALID_CLIP_GUARDS:
        valid = ", ".join(sorted(_VALID_CLIP_GUARDS))
        raise ValueError(f"Invalid clip_guard {clip_guard!r}; expected one of: {valid}")
    normalize_dither_mode(dither)


def _resample_frames_reflect(
    frames_ch: np.ndarray,
    in_sr: int,
    out_sr: int,
    *,
    quality: str = "VHQ",
) -> np.ndarray:
    """Resample channel-last (N, C) frames with reflection padding to prevent edge ringing."""
    n = frames_ch.shape[0]
    if n == 0 or in_sr == out_sr:
        return np.ascontiguousarray(frames_ch, dtype=np.float32)

    target_len = max(1, round(n * out_sr / in_sr))
    if n <= 1:
        resampled = soxr.resample(
            np.ascontiguousarray(frames_ch, dtype=np.float32),
            in_sr,
            out_sr,
            quality=quality,
        )
        return np.ascontiguousarray(resampled[:target_len], dtype=np.float32)

    g = math.gcd(in_sr, out_sr)
    step_in = in_sr // g
    step_out = out_sr // g
    max_pad = min(8192, n - 1)
    if step_in <= max_pad:
        pad = (max_pad // step_in) * step_in
        out_pad = (pad // step_in) * step_out
    else:
        pad = max_pad
        out_pad = round(pad * out_sr / in_sr)

    work = np.pad(frames_ch, ((pad, pad), (0, 0)), mode="reflect")
    resampled = soxr.resample(
        np.ascontiguousarray(work, dtype=np.float32),
        in_sr,
        out_sr,
        quality=quality,
    )
    end = out_pad + target_len
    if end > len(resampled):
        end = len(resampled)
        out_pad = max(0, end - target_len)
    return np.ascontiguousarray(resampled[out_pad:end], dtype=np.float32)


def prepare_export_frames(
    buffer: AudioBuffer,
    *,
    sample_rate: int = SAMPLE_RATE,
    subtype: str | None = None,
    clip_guard: ClipGuard = "warn",
    dither: DitherMode | bool = "auto",
    dither_seed: int | None = 0,
    context: str = "AudioBuffer.export",
    warn_stacklevel: int = 3,
) -> np.ndarray:
    """Shared fidelity pipeline: reflection-padded resample -> clip guard -> dither.

    Preserves ``float64`` dithered frames for integer PCM ``soundfile`` writes.
    Skips ``clip_guard`` and dithering for floating-point lossless subtypes
    (``FLOAT``, ``DOUBLE``).
    """
    _validate_wav_export_options(clip_guard, dither)
    norm_dither = normalize_dither_mode(dither)
    subtype_upper = subtype.upper() if subtype is not None else None
    is_float_subtype = subtype_upper in _FLOAT_WAV_SUBTYPES

    frames = buffer.to_frames_channels()
    if sample_rate != buffer.sample_rate and frames.shape[0] > 0:
        frames = _resample_frames_reflect(frames, buffer.sample_rate, sample_rate)

    if not is_float_subtype and frames.size > 0:
        bits = subtype_bit_depth(subtype_upper) if subtype_upper is not None else None
        lsb = (1.0 / float(1 << (bits - 1))) if bits is not None else 0.0

        abs_frames = np.abs(frames)
        clipped_count = int(np.count_nonzero(abs_frames > 1.0))
        if clipped_count > 0:
            peak = float(np.max(abs_frames))
            peak_dbfs = float(20.0 * np.log10(peak))
            msg = (
                f"{context}: peak {peak_dbfs:+.2f} dBFS exceeds 0 dBFS "
                f"({clipped_count} clipped samples)"
            )
            if clip_guard == "warn":
                warnings.warn(msg, UserWarning, stacklevel=warn_stacklevel)
            elif clip_guard == "raise":
                raise ValueError(msg)
            elif clip_guard == "limit":
                if lsb > 0.0:
                    margin_lsb = 5.0 if norm_dither == "noise_shaped" else 2.0
                    ceil = min(1.0 - margin_lsb * lsb, 1.0 - 1e-5)
                elif subtype_upper is None:
                    # Leave 0.5 dB headroom for lossy codec (MP3/OGG/AAC) MDCT overshoot.
                    ceil = float(10.0 ** (-0.5 / 20.0))
                else:
                    ceil = 1.0 - 1e-5
                frames = (frames.astype(np.float64) * (ceil / peak)).astype(np.float32)

        if subtype_upper is not None:
            frames = dither_for_subtype(
                frames,
                subtype=subtype_upper,
                mode=norm_dither,
                seed=dither_seed,
            )

    return frames


def _measure_true_peak_linear(
    frames_ch: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    oversample: int = 8,
    quality: str = "VHQ",
) -> float:
    """Return linear oversampled true peak of a channel-last (N, C) array."""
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


def _encode_m4a_frames(
    frames: np.ndarray,
    path: str | Path,
    *,
    sample_rate: int = SAMPLE_RATE,
    bitrate: str = "320k",
    codec: str = "aac",
    max_peak_dbfs: float | None = None,
    cutoff_hz: int | None = None,
    tags: Mapping[str, str] | None = None,
    warn_on_trim: bool = True,
) -> Path:
    """Shared ffmpeg M4A encoder used by AudioBuffer.save_m4a and core.export."""
    resolved_cutoff_hz = (
        _resolve_aac_cutoff_hz(bitrate, cutoff_hz)
        if (codec == "aac" or cutoff_hz is not None)
        else None
    )
    ffmpeg_bin = validate_m4a_export(
        bitrate=bitrate,
        codec=codec,
        max_peak_dbfs=max_peak_dbfs,
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = frames
    if max_peak_dbfs is not None and work.size > 0:
        peak = _measure_true_peak_linear(
            work, sample_rate=sample_rate, oversample=8, quality="VHQ"
        )
        ceil = float(10.0 ** (float(max_peak_dbfs) / 20.0))
        if peak > ceil and peak > 1e-9:
            scale = (ceil * (1.0 - 1e-6)) / peak
            trim_db = float(20.0 * np.log10(scale))
            peak_db = float(20.0 * np.log10(peak))
            work = (work.astype(np.float64) * scale).astype(np.float32)
            if warn_on_trim:
                warnings.warn(
                    f"AudioBuffer.save_m4a trimmed true peak from {peak_db:.2f} dBTP "
                    f"to {float(max_peak_dbfs):.2f} dBFS ({trim_db:.2f} dB attenuation).",
                    UserWarning,
                    stacklevel=3,
                )
    pcm = np.ascontiguousarray(work, dtype="<f4").tobytes()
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
        str(sample_rate),
        "-ac",
        str(CHANNELS),
        "-i",
        "pipe:0",
        "-c:a",
        codec,
        "-b:a",
        bitrate,
        *codec_flags,
    ]
    if tags:
        meta_key_map = {
            "title": "title",
            "artist": "artist",
            "album": "album",
            "comment": "comment",
            "bpm": "TBPM",
        }
        for key, value in tags.items():
            ff_key = meta_key_map.get(key)
            if ff_key is not None:
                cmd.extend(["-metadata", f"{ff_key}={value}"])
    cmd.extend(["-movflags", "+faststart", "-f", "ipod", str(out)])
    proc = subprocess.run(cmd, input=pcm, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg .m4a encoding failed (exit {proc.returncode}): {err}")
    return out


def _validate_m4a_codec_and_peak(
    *,
    codec: str | None = None,
    max_peak_dbfs: float | None = None,
) -> None:
    """Validate M4A codec and max_peak_dbfs values without checking ffmpeg availability."""
    if codec is not None and (
        not isinstance(codec, str) or not codec.strip() or codec.strip().startswith("-")
    ):
        raise ValueError(f"Invalid codec: {codec!r}")
    if max_peak_dbfs is not None:
        if isinstance(max_peak_dbfs, bool) or not isinstance(
            max_peak_dbfs, (int, float, np.floating)
        ):
            raise ValueError(f"Invalid max_peak_dbfs: {max_peak_dbfs!r}")
        if not np.isfinite(float(max_peak_dbfs)):
            raise ValueError(f"Invalid max_peak_dbfs: {max_peak_dbfs!r}")


def _validate_m4a_options(
    *,
    bitrate: str = "320k",
    codec: str = "aac",
    max_peak_dbfs: float | None = None,
) -> None:
    """Validate M4A export arguments without requiring ffmpeg on PATH."""
    if not isinstance(bitrate, str) or not bitrate.strip() or bitrate.strip().startswith("-"):
        raise ValueError(f"Invalid bitrate: {bitrate!r}")
    if codec is None:
        raise ValueError(f"Invalid codec: {codec!r}")
    _validate_m4a_codec_and_peak(codec=codec, max_peak_dbfs=max_peak_dbfs)


def validate_m4a_export(
    *,
    bitrate: str = "320k",
    codec: str = "aac",
    max_peak_dbfs: float | None = None,
) -> str:
    """Validate M4A export arguments and ffmpeg availability, returning the ffmpeg path."""
    _validate_m4a_options(
        bitrate=bitrate,
        codec=codec,
        max_peak_dbfs=max_peak_dbfs,
    )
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
    buf: AudioBuffer,
    max_peak_dbfs: float | None,
    *,
    sample_rate: int | None = None,
) -> float:
    """Return 8x true-peak attenuation in dB (<= 0.0) applied by `_encode_m4a_frames`."""
    if max_peak_dbfs is None or buf.num_samples == 0:
        return 0.0
    target_sr = buf.sample_rate if sample_rate is None else int(sample_rate)
    frames = buf.to_frames_channels()
    if target_sr != buf.sample_rate and frames.shape[0] > 0:
        frames = _resample_frames_reflect(frames, buf.sample_rate, target_sr, quality="VHQ")
    peak = _measure_true_peak_linear(
        frames, sample_rate=target_sr, oversample=8, quality="VHQ"
    )
    if peak <= 1e-9:
        return 0.0
    ceil = float(10.0 ** (float(max_peak_dbfs) / 20.0))
    if peak <= ceil:
        return 0.0
    scale = (ceil * (1.0 - 1e-6)) / peak
    return float(20.0 * np.log10(scale))
class AudioBuffer:
    """Canonical stereo audio buffer enforcing shape (2, N), float32, and 48000 Hz."""

    __slots__ = ("_data", "_frames_channels")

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
        buf = np.array(arr, dtype=np.float32, copy=True, order="C")
        buf.setflags(write=False)
        self._data: np.ndarray = buf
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
        if not np.all(np.isfinite(arr)):
            raise ValueError("AudioBuffer contains NaN or Inf samples.")
        buf = np.ascontiguousarray(arr, dtype=np.float32)
        if not buf.flags.owndata:
            buf = buf.copy()
        buf.setflags(write=False)
        obj = cls.__new__(cls)
        obj._data = buf
        obj._frames_channels = None
        return obj

    @property
    def sample_rate(self) -> int:
        """Canonical buffer sample rate (always 48000 Hz)."""
        return SAMPLE_RATE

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
    def load_wav(
        cls,
        path: str | Path,
        *,
        max_samples: int | None = None,
    ) -> AudioBuffer:
        """Read an audio file (WAV, FLAC, MP3, OGG, AIFF, or M4A) into a canonical AudioBuffer.

        When ``max_samples`` is provided, inspects audio metadata via ``sf.info``
        before decoding and streams frames in bounded chunks so compressed or
        malformed files cannot exceed ``max_samples`` frames at canonical
        ``SAMPLE_RATE`` (48 kHz).
        """
        p = Path(path)
        path_str = str(p)
        if max_samples is None:
            if p.suffix.lower() in {".m4a", ".aac", ".mp4"}:
                from vibewhl.core.stream import AudioStreamReader

                with AudioStreamReader(p, target_sample_rate=SAMPLE_RATE) as reader:
                    return reader.read_all()
            try:
                frames_ch, sr = sf.read(path_str, dtype="float32", always_2d=True)
                return cls.from_frames_channels(frames_ch, sample_rate=int(sr))
            except sf.LibsndfileError as sf_exc:
                if not p.is_file():
                    raise
                from vibewhl.core.stream import AudioStreamReader, _is_m4a_or_aac_file

                try:
                    with AudioStreamReader(p, target_sample_rate=SAMPLE_RATE) as reader:
                        return reader.read_all()
                except ValueError:
                    if not _is_m4a_or_aac_file(p):
                        raise sf_exc from None
                    raise

        if max_samples < 0:
            raise ValueError(f"max_samples must be >= 0, got {max_samples}")

        info = sf.info(path_str)
        sr = int(info.samplerate)
        if sr <= 0 or sr > _MAX_AUDIO_SAMPLE_RATE:
            raise ValueError(
                f"Audio file '{Path(path).name}' has unsupported sample rate: {sr} Hz"
            )
        if info.channels not in (1, 2):
            raise ValueError(
                f"Audio file '{Path(path).name}' has unsupported channel count: "
                f"{info.channels} (expected 1 or 2)"
            )
        if info.frames > 0:
            projected_frames = (info.frames * SAMPLE_RATE + sr - 1) // sr
            if projected_frames > max_samples:
                raise ValueError(
                    f"Audio file '{Path(path).name}' decoded sample count exceeds "
                    f"maximum allowed limit ({projected_frames} > {max_samples} "
                    f"samples at {SAMPLE_RATE} Hz)."
                )

        max_raw_frames = (max_samples * sr) // SAMPLE_RATE
        chunks: list[np.ndarray] = []
        total_raw = 0
        with sf.SoundFile(path_str, "r") as f:
            while True:
                remaining = max_raw_frames - total_raw
                to_read = min(_LOAD_WAV_CHUNK_FRAMES, remaining + 1)
                block = f.read(to_read, dtype="float32", always_2d=True)
                if block.shape[0] == 0:
                    break
                total_raw += block.shape[0]
                projected = (total_raw * SAMPLE_RATE + sr - 1) // sr
                if total_raw > max_raw_frames or projected > max_samples:
                    raise ValueError(
                        f"Audio file '{Path(path).name}' decoded sample count exceeds "
                        f"maximum allowed limit ({projected} > {max_samples} "
                        f"samples at {SAMPLE_RATE} Hz)."
                    )
                chunks.append(block)

        if chunks:
            frames_ch = np.concatenate(chunks, axis=0)
        else:
            frames_ch = np.empty((0, info.channels), dtype=np.float32)
        return cls.from_frames_channels(frames_ch, sample_rate=sr)

    def _prepare_wav_frames(
        self,
        label: str,
        subtype: str = "PCM_24",
        *,
        clip_guard: ClipGuard = "warn",
        dither: DitherMode = "auto",
        dither_seed: int | None = 0,
    ) -> np.ndarray:
        _validate_wav_export_options(clip_guard, dither)
        return _prepare_integer_pcm_frames(
            self.to_frames_channels(),
            subtype=subtype,
            clip_guard=clip_guard,
            dither=dither,
            dither_seed=dither_seed,
            caller="AudioBuffer.save_wav",
            path_label=label,
            stacklevel=4,
        )

    def save_wav_file(
        self,
        file: BinaryIO,
        subtype: str = "PCM_24",
        *,
        name: str = "<stream>",
        clip_guard: ClipGuard = "warn",
        dither: DitherMode = "auto",
        dither_seed: int | None = 0,
    ) -> None:
        """Write stereo WAV directly to an open binary file object via soundfile."""
        frames = self._prepare_wav_frames(
            name,
            subtype=subtype,
            clip_guard=clip_guard,
            dither=dither,
            dither_seed=dither_seed,
        )
        sf.write(file, frames, self.sample_rate, subtype=subtype, format="WAV")

    def save_wav(
        self,
        path: str | Path,
        subtype: str = "PCM_24",
        *,
        clip_guard: ClipGuard = "warn",
        dither: DitherMode | bool = "auto",
        dither_seed: int | None = 0,
    ) -> Path:
        """Write stereo WAV via soundfile with optional clip guard and TPDF/noise-shaped dither."""
        out = Path(path)
        frames = prepare_export_frames(
            self,
            sample_rate=self.sample_rate,
            subtype=subtype,
            clip_guard=clip_guard,
            dither=dither,
            dither_seed=dither_seed,
            context=f"AudioBuffer.save_wav({out.name!r}, subtype={subtype!r})",
            warn_stacklevel=3,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), frames, self.sample_rate, subtype=subtype)
        return out

    def export(
        self,
        path: str | Path,
        *,
        format: ExportFormat | str | None = None,
        sample_rate: int = SAMPLE_RATE,
        bit_depth: int | str | None = None,
        quality: str | float | None = None,
        bitrate: str | int | None = None,
        dither: DitherMode | bool = "auto",
        dither_seed: int | None = _UNSET,
        clip_guard: ClipGuard = "warn",
        m4a_codec: str = "aac",
        m4a_max_peak_dbfs: float | None = None,
        metadata: ExportMetadata | Mapping[str, Any] | None = None,
        config: ExportConfig | None = None,
    ) -> ExportResult:
        """Export stereo audio to WAV, FLAC, MP3, OGG, AIFF, or M4A.

        WAV, FLAC, MP3, OGG, and AIFF are written natively via ``soundfile``,
        ``pedalboard``, and ``soxr`` without requiring external binaries.
        M4A (AAC) remains optional via ``ffmpeg``.
        """
        from vibewhl.core.export import _UNSET as _EXPORT_UNSET
        from vibewhl.core.export import export_buffer

        return export_buffer(
            self,
            path,
            format=format,
            sample_rate=sample_rate,
            bit_depth=bit_depth,
            quality=quality,
            bitrate=bitrate,
            dither=dither,
            dither_seed=_EXPORT_UNSET if dither_seed is _UNSET else dither_seed,
            clip_guard=clip_guard,
            m4a_codec=m4a_codec,
            m4a_max_peak_dbfs=m4a_max_peak_dbfs,
            metadata=metadata,
            config=config,
        )

    def save_m4a(
        self,
        path: str | Path,
        *,
        bitrate: str = "320k",
        codec: str = "aac",
        max_peak_dbfs: float | None = None,
        cutoff_hz: int | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> Path:
        """Write stereo M4A (AAC) via ffmpeg with optional 8x true-peak headroom trim."""
        return _encode_m4a_frames(
            self.to_frames_channels(),
            path,
            sample_rate=self.sample_rate,
            bitrate=bitrate,
            codec=codec,
            max_peak_dbfs=max_peak_dbfs,
            cutoff_hz=cutoff_hz,
            tags=tags,
            warn_on_trim=True,
        )

    def apply_gain_db(self, gain_db: float) -> AudioBuffer:
        """Return a new AudioBuffer scaled by `gain_db`."""
        linear = float(10.0 ** (gain_db / 20.0))
        with np.errstate(over="ignore"):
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

        from vibewhl.core.dsp import safe_sosfilt

        fc = float(np.clip(mono_below_hz, 20.0, SAMPLE_RATE * 0.45))
        sec_lp = signal.butter(2, fc, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        a0, a1, a2 = sec_lp[0, 3], sec_lp[0, 4], sec_lp[0, 5]
        sos_ap = np.array([[a2, a1, a0, 1.0, a1, a2]], dtype=np.float64)

        l_f64 = self._data[0].astype(np.float64)
        r_f64 = self._data[1].astype(np.float64)
        mid = 0.5 * (l_f64 + r_f64)
        mid_ap = safe_sosfilt(sos_ap, mid)

        if w == 0.0:
            mid_f32 = mid_ap.astype(np.float32)
            out = np.empty_like(self._data)
            out[0] = mid_f32
            out[1] = mid_f32
            return AudioBuffer._from_trusted(out)

        side = 0.5 * (l_f64 - r_f64)
        sec_hp = signal.butter(2, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
        sos_hp = np.vstack((sec_hp, sec_hp))
        side_hp = safe_sosfilt(sos_hp, side)
        if w != 1.0:
            side_hp *= w

        out = np.empty_like(self._data)
        out[0] = (mid_ap + side_hp).astype(np.float32)
        out[1] = (mid_ap - side_hp).astype(np.float32)
        return AudioBuffer._from_trusted(out)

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

    def slice(
        self, start_sec: float = 0.0, end_sec: float | None = None
    ) -> AudioBuffer:
        """Return a new AudioBuffer sliced to ``[start_sec, end_sec)``."""
        start = _validate_finite_float("start_sec", start_sec, min_value=0.0)
        if end_sec is not None:
            end = _validate_finite_float("end_sec", end_sec, min_value=0.0)
            if end < start:
                raise ValueError(
                    f"end_sec ({end}) must be >= start_sec ({start})"
                )
            s1 = min(self.num_samples, round(end * self.sample_rate))
        else:
            s1 = self.num_samples
        s0 = min(self.num_samples, round(start * self.sample_rate))
        s1 = max(s0, s1)
        return AudioBuffer._from_trusted(self._data[:, s0:s1].copy())

    def fade_in(
        self, duration_ms: float, curve: FadeCurve = "cosine"
    ) -> AudioBuffer:
        """Return a new AudioBuffer with a fade-in of ``duration_ms`` using ``curve``."""
        dur = _validate_finite_float("duration_ms", duration_ms, min_value=0.0)
        _validate_fade_curve(curve)
        out = self._data.copy()
        n = min(self.num_samples, round(dur * self.sample_rate / 1000.0))
        if n > 0:
            ramp = _fade_ramp(n, curve).astype(np.float32)
            out[:, :n] *= ramp[np.newaxis, :]
        return AudioBuffer._from_trusted(out)

    def fade_out(
        self, duration_ms: float, curve: FadeCurve = "cosine"
    ) -> AudioBuffer:
        """Return a new AudioBuffer with a fade-out of ``duration_ms`` using ``curve``."""
        dur = _validate_finite_float("duration_ms", duration_ms, min_value=0.0)
        _validate_fade_curve(curve)
        out = self._data.copy()
        n = min(self.num_samples, round(dur * self.sample_rate / 1000.0))
        if n > 0:
            ramp = _fade_ramp(n, curve)[::-1].astype(np.float32)
            out[:, self.num_samples - n :] *= ramp[np.newaxis, :]
        return AudioBuffer._from_trusted(out)

    def concat(self, *others: AudioBuffer) -> AudioBuffer:
        """Return a new AudioBuffer concatenating ``self`` followed by ``others``."""
        for buf in others:
            if not isinstance(buf, AudioBuffer):
                raise TypeError(
                    f"concat() expected AudioBuffer, got {type(buf).__name__}"
                )
        if not others:
            return AudioBuffer._from_trusted(self._data.copy())
        out = np.concatenate([self._data, *(b._data for b in others)], axis=1)
        return AudioBuffer._from_trusted(out)

    def crossfade(
        self,
        other: AudioBuffer,
        duration_ms: float,
        curve: FadeCurve = "equal_power",
    ) -> AudioBuffer:
        """Return a new AudioBuffer joining ``self`` into ``other`` with a crossfade."""
        if not isinstance(other, AudioBuffer):
            raise TypeError(
                f"crossfade() expected AudioBuffer, got {type(other).__name__}"
            )
        dur = _validate_finite_float("duration_ms", duration_ms, min_value=0.0)
        _validate_fade_curve(curve)
        if self.num_samples == 0:
            return AudioBuffer._from_trusted(other._data.copy())
        if other.num_samples == 0:
            return AudioBuffer._from_trusted(self._data.copy())
        xfade = min(
            self.num_samples,
            other.num_samples,
            round(dur * self.sample_rate / 1000.0),
        )
        if xfade <= 0:
            return self.concat(other)
        total = self.num_samples + other.num_samples - xfade
        out = np.zeros((CHANNELS, total), dtype=np.float32)
        head_len = self.num_samples - xfade
        if head_len > 0:
            out[:, :head_len] = self._data[:, :head_len]
        fade_out_ramp, fade_in_ramp = _crossfade_ramps(xfade, curve)
        out[:, head_len : self.num_samples] = (
            self._data[:, head_len:] * fade_out_ramp[np.newaxis, :]
            + other._data[:, :xfade] * fade_in_ramp[np.newaxis, :]
        )
        if other.num_samples > xfade:
            out[:, self.num_samples :] = other._data[:, xfade:]
        return AudioBuffer(out)

    def reverse(self) -> AudioBuffer:
        """Return a time-reversed copy of this AudioBuffer."""
        return AudioBuffer._from_trusted(self._data[:, ::-1].copy())

    def normalize(self, target_dbfs: float = -1.0) -> AudioBuffer:
        """Return a peak-normalized copy scaled to ``target_dbfs`` (silent buffers stay silent)."""
        target = _validate_finite_float("target_dbfs", target_dbfs)
        if self.num_samples == 0:
            return AudioBuffer._from_trusted(self._data.copy())
        peak = float(np.max(np.abs(self._data)))
        if peak <= 1e-12:
            return AudioBuffer._from_trusted(self._data.copy())
        target_linear = float(10.0 ** (target / 20.0))
        scale = target_linear / peak
        out = (self._data.astype(np.float64) * scale).astype(np.float32)
        return AudioBuffer(out)

    def trim_silence(self, threshold_db: float = -60.0) -> AudioBuffer:
        """Return a new AudioBuffer with leading and trailing silence below ``threshold_db`` removed."""
        thresh_db = _validate_finite_float("threshold_db", threshold_db)
        if self.num_samples == 0:
            return AudioBuffer.silence(0)
        thresh_linear = float(10.0 ** (thresh_db / 20.0))
        active = np.max(np.abs(self._data), axis=0) > thresh_linear
        indices = np.flatnonzero(active)
        if indices.size == 0:
            return AudioBuffer.silence(0)
        start = int(indices[0])
        end = int(indices[-1]) + 1
        return AudioBuffer._from_trusted(self._data[:, start:end].copy())
