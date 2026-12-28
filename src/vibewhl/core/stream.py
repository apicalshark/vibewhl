"""Constant-memory streaming audio I/O backed by Pedalboard and ffmpeg fallback."""

from __future__ import annotations

import contextlib
import math
import shutil
import subprocess
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO, Literal, Self

import numpy as np
import pedalboard.io as pb_io
import soundfile as sf
import soxr

from vibewhl.core._m4a import (
    _measure_true_peak_linear,
    _resolve_aac_cutoff_hz,
    _safe_ffmpeg_file_arg,
)
from vibewhl.core.buffer import CHANNELS, SAMPLE_RATE, AudioBuffer, validate_m4a_export
from vibewhl.core.dither import DitherMode, StreamingDitherer
from vibewhl.core.errors import (
    AssetNotFoundError,
    CorruptAudioError,
    DSPExecutionError,
    ParameterValidationError,
)
from vibewhl.core.export import (
    ExportFormat,
    _resolve_bit_depth_subtype,
    _resolve_lossy_quality,
)

_LOSSLESS_STREAM_FORMATS: frozenset[ExportFormat] = frozenset(
    {ExportFormat.WAV, ExportFormat.FLAC, ExportFormat.AIFF}
)
_VALID_SOXR_QUALITIES: frozenset[str] = frozenset({"QQ", "LQ", "MQ", "HQ", "VHQ"})
_VALID_CLIP_GUARDS: frozenset[str] = frozenset({"warn", "raise", "none"})

_NATIVE_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif"}
)
_FFMPEG_FALLBACK_EXTENSIONS: frozenset[str] = frozenset(
    {".m4a", ".aac", ".mp4", ".mov", ".m4v"}
)
_BYTES_PER_F32_STEREO_FRAME: int = CHANNELS * 4


def _is_m4a_or_aac_file(path: Path) -> bool:
    """Return True if ``path`` looks like an M4A/MP4/AAC container by extension or magic bytes."""
    suffix = path.suffix.lower()
    if suffix in _FFMPEG_FALLBACK_EXTENSIONS:
        return True
    if suffix in _NATIVE_AUDIO_EXTENSIONS:
        return False
    try:
        with path.open("rb") as fh:
            header = fh.read(12)
    except OSError:
        return False
    if len(header) >= 8 and header[4:8] == b"ftyp":
        return True
    # ADTS AAC sync word has 0xFFF prefix and layer bits (header[1] & 0x06) == 0;
    # MPEG Layer I/II/III (e.g. MP3) has (header[1] & 0x06) != 0.
    return (
        len(header) >= 2
        and header[0] == 0xFF
        and (header[1] & 0xF0) == 0xF0
        and (header[1] & 0x06) == 0
    )


def _normalize_channels(arr: np.ndarray) -> np.ndarray:
    """Normalize a channel-first ``(C, N)`` float32 array to canonical stereo ``(2, N)``."""
    data = np.asarray(arr, dtype=np.float32)
    if data.ndim == 1:
        data = np.vstack([data, data])
    elif data.ndim == 2:
        if data.shape[0] == 1:
            data = np.vstack([data, data])
        elif data.shape[0] != CHANNELS:
            raise ParameterValidationError(
                f"Expected 1 or 2 channels, got {data.shape[0]}"
            )
    else:
        raise ParameterValidationError(
            f"Expected 1D or 2D audio array, got {data.ndim}D"
        )
    return np.ascontiguousarray(data, dtype=np.float32)


class AudioStreamReader:
    """Constant-memory streaming audio reader with on-the-fly resampling.

    Uses ``pedalboard.io.AudioFile`` (and ``resampled_to()``) for native formats
    (WAV, FLAC, MP3, OGG, AIFF, and M4A/AAC on macOS), and falls back to a
    streaming ``ffmpeg`` stdout pipe for M4A/AAC on platforms without native
    Pedalboard decoding.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        target_sample_rate: int = SAMPLE_RATE,
        resampling_quality: Any | None = None,
        audio_stream_index: int | None = None,
        allow_ffmpeg: bool = False,
    ) -> None:
        if (
            isinstance(target_sample_rate, bool)
            or not isinstance(target_sample_rate, int)
            or target_sample_rate <= 0
        ):
            raise ParameterValidationError(
                f"target_sample_rate must be a positive integer, got {target_sample_rate!r}"
            )

        self._path = Path(path)
        if not self._path.is_file():
            raise AssetNotFoundError(f"Audio file not found: {self._path}")

        self._target_sample_rate = int(target_sample_rate)
        if audio_stream_index is not None and (
            isinstance(audio_stream_index, bool)
            or not isinstance(audio_stream_index, int)
            or audio_stream_index < 0
        ):
            raise ParameterValidationError(
                f"audio_stream_index must be a non-negative integer, got {audio_stream_index!r}"
            )
        self._audio_stream_index: int | None = audio_stream_index
        self._allow_ffmpeg = bool(allow_ffmpeg)
        self._frames_read: int = 0
        self._closed: bool = False
        self._eof: bool = False
        self._backend: Literal["pedalboard", "ffmpeg"] = "pedalboard"
        self._raw_file: Any | None = None
        self._reader: Any | None = None
        self._resampler: soxr.ResampleStream | None = None
        self._resample_buf: np.ndarray = np.zeros((CHANNELS, 0), dtype=np.float32)
        self._raw_eof: bool = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._source_sample_rate: int = self._target_sample_rate
        self._source_channels: int = CHANNELS
        self._frames: int | None = None

        raw_file: Any
        try:
            raw_file = pb_io.AudioFile(str(self._path), "r")
        except Exception as exc:  # noqa: BLE001
            if _is_m4a_or_aac_file(self._path):
                self._open_ffmpeg_pipe()
                return
            try:
                import soundfile as sf

                sf_obj = sf.SoundFile(str(self._path), mode="r")

                class _SoundFileStreamAdapter:
                    def __init__(self, f: Any) -> None:
                        self._f = f
                        self.num_channels = int(f.channels)
                        self.samplerate = float(f.samplerate)
                        self.frames = int(f.frames)

                    def read(self, n: int) -> np.ndarray:
                        arr = self._f.read(int(n), dtype="float32", always_2d=True)
                        if arr.size == 0:
                            return np.zeros((self.num_channels, 0), dtype=np.float32)
                        return np.ascontiguousarray(arr.T, dtype=np.float32)

                    def close(self) -> None:
                        self._f.close()

                raw_file = _SoundFileStreamAdapter(sf_obj)
            except Exception:  # noqa: BLE001
                raise CorruptAudioError(
                    f"Failed to open/decode audio file '{self._path}': {exc}",
                    path=str(self._path),
                    hint=(
                        "Verify the file is a valid, uncorrupted WAV/RF64/W64/FLAC/MP3/OGG/OPUS/AIFF "
                        "audio file or re-export it."
                    ),
                ) from exc

        try:
            src_ch = int(raw_file.num_channels)
            if src_ch not in (1, 2):
                raise ParameterValidationError(
                    f"Expected 1 or 2 channels, got {src_ch}"
                )
            src_sr = round(float(raw_file.samplerate))
            self._source_sample_rate = src_sr
            self._source_channels = src_ch
            self._raw_file = raw_file
            self._reader = raw_file
            if src_sr != self._target_sample_rate:
                soxr_q = (
                    resampling_quality.upper()
                    if isinstance(resampling_quality, str)
                    and resampling_quality.upper() in _VALID_SOXR_QUALITIES
                    else "VHQ"
                )
                self._resampler = soxr.ResampleStream(
                    src_sr,
                    self._target_sample_rate,
                    CHANNELS,
                    dtype="float32",
                    quality=soxr_q,
                )
                try:
                    raw_frames = int(raw_file.frames)
                    self._frames = round(raw_frames * self._target_sample_rate / src_sr)
                except (AttributeError, RuntimeError, ValueError):
                    self._frames = None
            else:
                try:
                    self._frames = int(raw_file.frames)
                except (AttributeError, RuntimeError, ValueError):
                    self._frames = None
        except Exception:
            raw_file.close()
            raise

    def _open_ffmpeg_pipe(self) -> None:
        if not self._allow_ffmpeg:
            raise DSPExecutionError(
                f"Cannot decode {self._path.name!r} natively with Pedalboard; optional host "
                "'ffmpeg' fallback is disabled by default (ADR 0012). Pass allow_ffmpeg=True "
                "to opt into host ffmpeg decoding, or use a native format "
                "(WAV, FLAC, AIFF, OGG, MP3)."
            )
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise DSPExecutionError(
                "Optional host 'ffmpeg' executable not found on PATH; required only for opt-in "
                ".m4a/.aac decoding on this platform. Ensure 'ffmpeg' is installed and available "
                "on PATH, or use a native format (WAV, FLAC, AIFF, OGG, MP3)."
            )
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            _safe_ffmpeg_file_arg(self._path),
        ]
        if self._audio_stream_index is not None:
            cmd.extend(["-map", f"0:a:{self._audio_stream_index}"])
        cmd.extend(
            [
                "-vn",
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ar",
                str(self._target_sample_rate),
                "-ac",
                str(CHANNELS),
                "pipe:1",
            ]
        )
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._backend = "ffmpeg"
        self._source_sample_rate = self._target_sample_rate
        self._source_channels = CHANNELS
        self._frames = None

    @property
    def path(self) -> Path:
        return self._path

    @property
    def sample_rate(self) -> int:
        return self._target_sample_rate

    @property
    def source_sample_rate(self) -> int:
        return self._source_sample_rate

    @property
    def num_channels(self) -> int:
        return CHANNELS

    @property
    def source_channels(self) -> int:
        return self._source_channels

    @property
    def frames(self) -> int | None:
        return self._frames

    @property
    def frames_read(self) -> int:
        return self._frames_read

    @property
    def backend(self) -> Literal["pedalboard", "ffmpeg"]:
        return self._backend

    @property
    def closed(self) -> bool:
        return self._closed

    def read_array(self, num_frames: int) -> np.ndarray:
        """Read up to ``num_frames`` frames as a canonical stereo ``(2, M)`` float32 array."""
        if self._closed:
            raise ParameterValidationError("I/O operation on closed AudioStreamReader")
        if (
            isinstance(num_frames, bool)
            or not isinstance(num_frames, int)
            or num_frames < 0
        ):
            raise ParameterValidationError(
                f"num_frames must be a non-negative integer, got {num_frames!r}"
            )
        if num_frames == 0 or self._eof:
            return np.zeros((CHANNELS, 0), dtype=np.float32)

        if self._backend == "pedalboard":
            assert self._reader is not None
            if self._resampler is not None:
                while self._resample_buf.shape[1] < num_frames and not self._raw_eof:
                    need_out = num_frames - self._resample_buf.shape[1]
                    raw_need = max(
                        4096,
                        math.ceil(
                            need_out
                            * self._source_sample_rate
                            / self._target_sample_rate
                        )
                        + 64,
                    )
                    raw = self._reader.read(raw_need)
                    if raw.shape[1] == 0:
                        self._raw_eof = True
                        flushed = self._resampler.resample_chunk(
                            np.empty((0, CHANNELS), dtype=np.float32),
                            last=True,
                        )
                        if flushed.ndim == 1:
                            flushed = flushed[:, np.newaxis]
                        if flushed.shape[0] > 0:
                            tail = np.ascontiguousarray(flushed.T, dtype=np.float32)
                            self._resample_buf = (
                                np.concatenate([self._resample_buf, tail], axis=1)
                                if self._resample_buf.shape[1] > 0
                                else tail
                            )
                    else:
                        norm = _normalize_channels(raw)
                        frames_ch = np.ascontiguousarray(norm.T, dtype=np.float32)
                        res = self._resampler.resample_chunk(frames_ch, last=False)
                        if res.ndim == 1:
                            res = res[:, np.newaxis]
                        if res.shape[0] > 0:
                            chunk = np.ascontiguousarray(res.T, dtype=np.float32)
                            self._resample_buf = (
                                np.concatenate([self._resample_buf, chunk], axis=1)
                                if self._resample_buf.shape[1] > 0
                                else chunk
                            )
                if self._resample_buf.shape[1] == 0:
                    self._eof = True
                    return np.zeros((CHANNELS, 0), dtype=np.float32)
                take = min(num_frames, self._resample_buf.shape[1])
                out = np.ascontiguousarray(
                    self._resample_buf[:, :take], dtype=np.float32
                )
                self._resample_buf = (
                    self._resample_buf[:, take:]
                    if take < self._resample_buf.shape[1]
                    else np.zeros((CHANNELS, 0), dtype=np.float32)
                )
                self._frames_read += int(out.shape[1])
                return out

            raw = self._reader.read(num_frames)
            if raw.shape[1] == 0:
                self._eof = True
                return np.zeros((CHANNELS, 0), dtype=np.float32)
            out = _normalize_channels(raw)
            self._frames_read += int(out.shape[1])
            return out

        assert self._proc is not None and self._proc.stdout is not None
        byte_count = num_frames * _BYTES_PER_F32_STEREO_FRAME
        raw_bytes = self._proc.stdout.read(byte_count)
        usable = (
            len(raw_bytes) // _BYTES_PER_F32_STEREO_FRAME
        ) * _BYTES_PER_F32_STEREO_FRAME
        if usable == 0:
            self._eof = True
            stderr_bytes = (
                self._proc.stderr.read() if self._proc.stderr is not None else b""
            )
            rc = self._proc.wait()
            if rc != 0:
                err = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise DSPExecutionError(
                    f"ffmpeg audio decoding failed (exit {rc}): {err}"
                )
            return np.zeros((CHANNELS, 0), dtype=np.float32)

        interleaved = np.frombuffer(raw_bytes[:usable], dtype="<f4").reshape(
            -1, CHANNELS
        )
        out = np.ascontiguousarray(interleaved.T, dtype=np.float32)
        self._frames_read += int(out.shape[1])
        return out

    def read(self, num_frames: int) -> AudioBuffer:
        """Read up to ``num_frames`` frames as a canonical 48 kHz stereo ``AudioBuffer``."""
        if self._target_sample_rate != SAMPLE_RATE:
            raise ParameterValidationError(
                f"AudioStreamReader.read() requires target_sample_rate={SAMPLE_RATE} to return "
                f"AudioBuffer (got {self._target_sample_rate}); use read_array(), "
                "iter_arrays(), or read_all_arrays() instead."
            )
        arr = self.read_array(num_frames)
        if arr.shape[1] == 0:
            return AudioBuffer.silence(0)
        return AudioBuffer(arr)

    def iter_arrays(self, chunk_frames: int = SAMPLE_RATE) -> Iterator[np.ndarray]:
        """Yield consecutive channel-first ``(2, M)`` float32 array chunks of up to ``chunk_frames``."""
        if (
            isinstance(chunk_frames, bool)
            or not isinstance(chunk_frames, int)
            or chunk_frames <= 0
        ):
            raise ParameterValidationError(
                f"chunk_frames must be a positive integer, got {chunk_frames!r}"
            )
        while True:
            chunk = self.read_array(chunk_frames)
            if chunk.shape[1] == 0:
                break
            yield chunk

    def read_all_arrays(self, chunk_frames: int = SAMPLE_RATE) -> np.ndarray:
        """Read the entire remaining stream into a single ``(2, N)`` float32 array."""
        chunks = list(self.iter_arrays(chunk_frames))
        if not chunks:
            return np.zeros((CHANNELS, 0), dtype=np.float32)
        if len(chunks) == 1:
            return np.ascontiguousarray(chunks[0], dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(chunks, axis=1), dtype=np.float32)

    def iter_chunks(self, chunk_frames: int = SAMPLE_RATE) -> Iterator[AudioBuffer]:
        """Yield consecutive ``AudioBuffer`` chunks of up to ``chunk_frames`` samples."""
        if (
            isinstance(chunk_frames, bool)
            or not isinstance(chunk_frames, int)
            or chunk_frames <= 0
        ):
            raise ParameterValidationError(
                f"chunk_frames must be a positive integer, got {chunk_frames!r}"
            )
        if self._target_sample_rate != SAMPLE_RATE:
            raise ParameterValidationError(
                f"AudioStreamReader.iter_chunks() requires target_sample_rate={SAMPLE_RATE} "
                f"to return AudioBuffer chunks (got {self._target_sample_rate}); "
                "use iter_arrays() or read_all_arrays() instead."
            )
        while True:
            chunk = self.read(chunk_frames)
            if chunk.num_samples == 0:
                break
            yield chunk

    def read_all(self, chunk_frames: int = SAMPLE_RATE) -> AudioBuffer:
        """Read the entire remaining stream into a single canonical ``AudioBuffer``."""
        if self._target_sample_rate != SAMPLE_RATE:
            raise ParameterValidationError(
                f"AudioStreamReader.read_all() requires target_sample_rate={SAMPLE_RATE} "
                f"to return AudioBuffer (got {self._target_sample_rate}); "
                "use read_all_arrays() or iter_arrays() instead."
            )
        chunks = [chunk.data for chunk in self.iter_chunks(chunk_frames)]
        if not chunks:
            return AudioBuffer.silence(0)
        if len(chunks) == 1:
            return AudioBuffer(chunks[0])
        return AudioBuffer(
            np.ascontiguousarray(np.concatenate(chunks, axis=1), dtype=np.float32)
        )

    def close(self) -> None:
        """Close the underlying file or ffmpeg subprocess."""
        if self._closed:
            return
        self._closed = True
        if self._reader is not None and self._reader is not self._raw_file:
            with contextlib.suppress(Exception):
                self._reader.close()
        if self._raw_file is not None:
            with contextlib.suppress(Exception):
                self._raw_file.close()
        self._reader = None
        self._raw_file = None
        self._resampler = None
        self._resample_buf = np.zeros((CHANNELS, 0), dtype=np.float32)

        if self._proc is not None:
            proc = self._proc
            self._proc = None
            if proc.stdout is not None:
                with contextlib.suppress(Exception):
                    proc.stdout.close()
            if proc.stderr is not None:
                with contextlib.suppress(Exception):
                    proc.stderr.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class AudioStreamWriter:
    """Constant-memory streaming audio writer backed by ``pedalboard.io.AudioFile``.

    Supports streaming writes for WAV, FLAC, MP3, OGG, and AIFF natively via
    ``pedalboard.io.AudioFile``, and streaming M4A writes via an ``ffmpeg``
    stdin pipe.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        sample_rate: int = SAMPLE_RATE,
        num_channels: int = CHANNELS,
        format: ExportFormat | str | None = None,
        quality: str | float | None = None,
        bit_depth: int | str | None = None,
        dither: DitherMode | bool | str | None = "auto",
        dither_seed: int | None = 0,
        clip_guard: Literal["warn", "raise", "none"] = "warn",
        m4a_max_peak_dbfs: float | None = None,
        cutoff_hz: int | None = None,
    ) -> None:
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, int)
            or sample_rate <= 0
        ):
            raise ParameterValidationError(
                f"sample_rate must be a positive integer, got {sample_rate!r}"
            )
        if (
            isinstance(num_channels, bool)
            or not isinstance(num_channels, int)
            or num_channels not in (1, 2)
        ):
            raise ParameterValidationError(
                f"num_channels must be 1 or 2, got {num_channels!r}"
            )

        cg_norm = str(clip_guard).strip().lower()
        if cg_norm == "limit":
            raise ParameterValidationError(
                "clip_guard='limit' is not supported in single-pass AudioStreamWriter "
                "because full-file peak normalization requires knowing the global peak "
                "ahead of time; use export_buffer() or two-pass normalization."
            )
        if cg_norm not in _VALID_CLIP_GUARDS:
            valid = ", ".join(sorted(_VALID_CLIP_GUARDS))
            raise ParameterValidationError(
                f"Unknown clip_guard={clip_guard!r}. Valid modes for AudioStreamWriter: {valid}"
            )

        self._path = Path(path)
        self._sample_rate = int(sample_rate)
        self._num_channels = int(num_channels)
        self._frames_written: int = 0
        self._closed: bool = False
        self._backend: Literal["soundfile", "pedalboard", "ffmpeg"] = "pedalboard"
        self._file: Any | None = None
        self._raw_stream: BinaryIO | None = None
        self._sf_file: sf.SoundFile | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._resampler: soxr.ResampleStream | None = None
        self._resampler_in_rate: int | None = None
        self._input_mode: Literal["buffer", "array"] | None = None
        self._clip_guard: Literal["warn", "raise", "none"] = cg_norm  # type: ignore[assignment]
        self._peak_max: float = 0.0
        self._clipped_samples: int = 0
        self._clip_warned: bool = False
        self._m4a_max_peak_dbfs: float | None = (
            float(m4a_max_peak_dbfs) if m4a_max_peak_dbfs is not None else None
        )
        self._m4a_peak_exceeded_chunks: int = 0
        self._m4a_peak_max: float = 0.0
        self._m4a_peak_warned: bool = False
        self._subtype: str | None = None
        self._ditherer: StreamingDitherer | None = None

        fmt = (
            ExportFormat.parse(format)
            if format is not None
            else ExportFormat.from_path(self._path)
        )
        self._format = fmt
        subtype = _resolve_bit_depth_subtype(bit_depth, fmt)
        self._subtype = subtype

        if fmt == ExportFormat.M4A:
            resolved_q = _resolve_lossy_quality(quality, fmt)
            bitrate = str(resolved_q) if resolved_q is not None else "320k"
            resolved_cutoff_hz = _resolve_aac_cutoff_hz(bitrate, cutoff_hz)
            ffmpeg_bin = validate_m4a_export(
                bitrate=bitrate,
                codec="aac",
                max_peak_dbfs=m4a_max_peak_dbfs,
            )
            self._path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "f32le",
                "-ar",
                str(self._sample_rate),
                "-ac",
                str(self._num_channels),
                "-i",
                "pipe:0",
                "-c:a",
                "aac",
                "-b:a",
                bitrate,
                "-aac_pns",
                "0",
            ]
            if resolved_cutoff_hz is not None:
                cmd.extend(["-cutoff", str(resolved_cutoff_hz)])
            cmd.extend(
                [
                    "-movflags",
                    "+faststart",
                    "-f",
                    "ipod",
                    _safe_ffmpeg_file_arg(self._path),
                ]
            )
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self._backend = "ffmpeg"
        elif fmt in _LOSSLESS_STREAM_FORMATS:
            assert subtype is not None
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._sf_file = sf.SoundFile(
                str(self._path),
                mode="w",
                samplerate=self._sample_rate,
                channels=self._num_channels,
                format=fmt.value.upper(),
                subtype=subtype,
            )
            self._ditherer = StreamingDitherer(
                subtype=subtype,
                mode=dither,
                seed=dither_seed,
                num_channels=self._num_channels,
            )
            self._backend = "soundfile"
        else:
            resolved_quality = _resolve_lossy_quality(quality, fmt)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            kwargs: dict[str, Any] = {
                "samplerate": self._sample_rate,
                "num_channels": self._num_channels,
                "format": fmt.value,
            }
            if resolved_quality is not None:
                kwargs["quality"] = resolved_quality
            raw_stream = self._path.open("wb")
            self._raw_stream = raw_stream
            try:
                self._file = pb_io.AudioFile(raw_stream, "w", **kwargs)
            except Exception:
                self._raw_stream = None
                raw_stream.close()
                raise
            self._backend = "pedalboard"

    @property
    def path(self) -> Path:
        return self._path

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def num_channels(self) -> int:
        return self._num_channels

    @property
    def frames_written(self) -> int:
        return self._frames_written

    @property
    def backend(self) -> Literal["soundfile", "pedalboard", "ffmpeg"]:
        return self._backend

    @property
    def closed(self) -> bool:
        return self._closed

    def _check_clip_guard(self, arr: np.ndarray) -> None:
        if self._clip_guard == "none" or self._subtype in {"FLOAT", "DOUBLE"}:
            return
        abs_arr = np.abs(arr)
        chunk_peak = float(np.max(abs_arr))
        if chunk_peak > 1.0:
            clipped = int(np.sum(abs_arr > 1.0))
            if self._clip_guard == "raise":
                peak_db = 20.0 * math.log10(chunk_peak)
                raise ParameterValidationError(
                    f"AudioStreamWriter clip_guard='raise': peak {peak_db:+.2f} dBFS "
                    f"({clipped} clipped sample(s)) exceeds 0.0 dBFS full scale."
                )
            self._peak_max = max(self._peak_max, chunk_peak)
            self._clipped_samples += clipped
        if (
            self._format == ExportFormat.M4A
            and self._m4a_max_peak_dbfs is not None
            and arr.shape[1] > 0
        ):
            tp = _measure_true_peak_linear(
                arr.T,
                sample_rate=self._sample_rate,
                oversample=8,
                quality="VHQ",
            )
            ceil = float(10.0 ** (self._m4a_max_peak_dbfs / 20.0))
            if tp > ceil:
                if self._clip_guard == "raise":
                    tp_db = 20.0 * math.log10(max(1e-12, tp))
                    raise ParameterValidationError(
                        f"AudioStreamWriter clip_guard='raise': M4A 8x true peak "
                        f"{tp_db:+.2f} dBTP exceeds m4a_max_peak_dbfs="
                        f"{self._m4a_max_peak_dbfs:+.2f} dBFS; use export_buffer() "
                        "for global peak trimming."
                    )
                self._m4a_peak_exceeded_chunks += 1
                self._m4a_peak_max = max(self._m4a_peak_max, tp)

    def _write_frames(self, arr: np.ndarray) -> int:
        n = int(arr.shape[1])
        if n == 0:
            return 0
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        self._check_clip_guard(arr)
        if self._backend == "soundfile":
            assert self._sf_file is not None
            if (
                self._ditherer is not None
                and self._ditherer.bit_depth is not None
                and self._ditherer.mode != "none"
            ):
                frames_f64 = self._ditherer.process(arr.T)
                self._sf_file.write(frames_f64)
            else:
                self._sf_file.write(np.ascontiguousarray(arr.T, dtype=np.float32))
        elif self._backend == "pedalboard":
            assert self._file is not None
            self._file.write(arr)
        else:
            assert self._proc is not None and self._proc.stdin is not None
            pcm = np.ascontiguousarray(arr.T, dtype="<f4").tobytes()
            self._proc.stdin.write(pcm)
        self._frames_written += n
        return n

    def write(self, audio: AudioBuffer | np.ndarray) -> int:
        """Write an ``AudioBuffer`` or channel-first ``(C, N)`` float32 array chunk.

        When an ``AudioBuffer`` has ``sample_rate != self.sample_rate``, chunks are
        resampled in constant memory via a stateful ``soxr.ResampleStream`` (``VHQ``)
        and trailing frames are flushed on :meth:`close`.
        """
        if self._closed:
            raise ParameterValidationError("I/O operation on closed AudioStreamWriter")
        needs_resample = False
        in_rate = self._sample_rate
        if isinstance(audio, AudioBuffer):
            in_rate = int(audio.sample_rate)
            needs_resample = in_rate != self._sample_rate
            if needs_resample:
                if self._input_mode == "array":
                    raise ParameterValidationError(
                        "Cannot mix AudioBuffer inputs requiring resampling with raw "
                        "np.ndarray writes on the same AudioStreamWriter instance."
                    )
                if (
                    self._resampler_in_rate is not None
                    and self._resampler_in_rate != in_rate
                ):
                    raise ParameterValidationError(
                        f"Cannot change AudioBuffer sample_rate mid-stream "
                        f"({self._resampler_in_rate} Hz -> {in_rate} Hz)."
                    )
                self._input_mode = "buffer"
            else:
                if self._resampler is not None:
                    raise ParameterValidationError(
                        f"Cannot change AudioBuffer sample_rate mid-stream "
                        f"({self._resampler_in_rate} Hz -> {in_rate} Hz)."
                    )
                if self._input_mode is None:
                    self._input_mode = "buffer"
            arr = audio.data
        else:
            if self._resampler is not None:
                raise ParameterValidationError(
                    "Cannot mix raw np.ndarray writes with resampled AudioBuffer "
                    "writes on the same AudioStreamWriter instance."
                )
            self._input_mode = "array"
            arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[np.newaxis, :]
            elif arr.ndim != 2:
                raise ParameterValidationError(
                    f"Expected 1D or 2D audio array, got {arr.ndim}D"
                )
            if not np.all(np.isfinite(arr)):
                raise ParameterValidationError(
                    "AudioStreamWriter.write() received non-finite samples (NaN or Inf)."
                )

        if arr.shape[0] != self._num_channels:
            if arr.shape[0] == 1 and self._num_channels == 2:
                arr = np.vstack([arr, arr])
            elif arr.shape[0] == 2 and self._num_channels == 1:
                arr = (0.5 * (arr[0:1, :] + arr[1:2, :])).astype(np.float32, copy=False)
            else:
                raise ParameterValidationError(
                    f"Expected {self._num_channels} channel(s), got {arr.shape[0]}"
                )

        if int(arr.shape[1]) == 0:
            return 0

        if needs_resample:
            if self._resampler is None:
                self._resampler = soxr.ResampleStream(
                    in_rate,
                    self._sample_rate,
                    self._num_channels,
                    dtype="float32",
                    quality="VHQ",
                )
                self._resampler_in_rate = in_rate
            frames_ch = np.ascontiguousarray(arr.T, dtype=np.float32)
            resampled = self._resampler.resample_chunk(frames_ch, last=False)
            if resampled.ndim == 1:
                resampled = resampled[:, np.newaxis]
            if resampled.shape[0] == 0:
                return 0
            out_arr = np.ascontiguousarray(resampled.T, dtype=np.float32)
            if not np.all(np.isfinite(out_arr)):
                raise ParameterValidationError(
                    "AudioStreamWriter.write() produced non-finite samples after resampling."
                )
            return self._write_frames(out_arr)

        return self._write_frames(arr)

    def flush(self) -> None:
        if self._closed:
            raise ParameterValidationError("I/O operation on closed AudioStreamWriter")
        if self._sf_file is not None:
            self._sf_file.flush()
        elif self._file is not None:
            self._file.flush()
        elif self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.flush()

    def close(self) -> None:
        """Flush any resampler state and close the underlying output stream."""
        if self._closed:
            return
        try:
            if self._resampler is not None:
                resampler = self._resampler
                self._resampler = None
                tail = resampler.resample_chunk(
                    np.empty((0, self._num_channels), dtype=np.float32),
                    last=True,
                )
                if tail.ndim == 1:
                    tail = tail[:, np.newaxis]
                if tail.shape[0] > 0:
                    tail_arr = np.ascontiguousarray(tail.T, dtype=np.float32)
                    if not np.all(np.isfinite(tail_arr)):
                        raise ParameterValidationError(
                            "AudioStreamWriter.close() produced non-finite samples during resampler flush."
                        )
                    self._write_frames(tail_arr)
        finally:
            self._closed = True
            if self._sf_file is not None:
                sf_file = self._sf_file
                self._sf_file = None
                sf_file.close()
            if self._file is not None:
                f = self._file
                self._file = None
                f.close()
            if self._raw_stream is not None:
                raw = self._raw_stream
                self._raw_stream = None
                raw.close()
            if (
                self._clip_guard == "warn"
                and self._clipped_samples > 0
                and not self._clip_warned
            ):
                self._clip_warned = True
                peak_db = 20.0 * math.log10(max(1e-12, self._peak_max))
                warnings.warn(
                    f"AudioStreamWriter clipped {self._clipped_samples} sample(s) "
                    f"(peak {peak_db:+.2f} dBFS) writing {self._path.name} "
                    f"({self._subtype or self._format.value}).",
                    UserWarning,
                    stacklevel=2,
                )
            if (
                self._clip_guard == "warn"
                and self._m4a_peak_exceeded_chunks > 0
                and self._m4a_max_peak_dbfs is not None
                and not self._m4a_peak_warned
            ):
                self._m4a_peak_warned = True
                tp_db = 20.0 * math.log10(max(1e-12, self._m4a_peak_max))
                warnings.warn(
                    f"AudioStreamWriter M4A 8x true peak ({tp_db:+.2f} dBTP) exceeded "
                    f"m4a_max_peak_dbfs={self._m4a_max_peak_dbfs:+.2f} dBFS in "
                    f"{self._m4a_peak_exceeded_chunks} chunk(s) writing {self._path.name}; "
                    "use export_buffer() for global peak trimming.",
                    UserWarning,
                    stacklevel=2,
                )
            if self._proc is not None:
                proc = self._proc
                self._proc = None
                if proc.stdin is not None:
                    with contextlib.suppress(Exception):
                        proc.stdin.close()
                stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
                if proc.stderr is not None:
                    with contextlib.suppress(Exception):
                        proc.stderr.close()
                rc = proc.wait()
                if rc != 0:
                    err = stderr_bytes.decode("utf-8", errors="replace").strip()
                    raise DSPExecutionError(
                        f"ffmpeg .m4a encoding failed (exit {rc}): {err}"
                    )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def read_audio_file(
    path: str | Path,
    *,
    chunk_frames: int = SAMPLE_RATE,
    allow_ffmpeg: bool = False,
) -> AudioBuffer:
    """Decode any supported audio file into a canonical 48 kHz stereo ``AudioBuffer``."""
    with AudioStreamReader(
        path,
        target_sample_rate=SAMPLE_RATE,
        allow_ffmpeg=allow_ffmpeg,
    ) as reader:
        return reader.read_all(chunk_frames=chunk_frames)


__all__ = [
    "AudioStreamReader",
    "AudioStreamWriter",
    "read_audio_file",
]
